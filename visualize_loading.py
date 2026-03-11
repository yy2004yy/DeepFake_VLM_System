"""
可视化模型权重加载过程的示例脚本
展示 from_pretrained() 的内部工作流程
"""
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
import os
import time
from pathlib import Path


def get_project_root():
    """获取项目根目录"""
    return Path(__file__).resolve().parent


def visualize_loading_process(model_path, cache_dir):
    """
    可视化模型加载过程
    
    这个函数展示了 from_pretrained() 内部发生的事情
    """
    print("="*70)
    print("🔍 模型权重加载过程可视化")
    print("="*70)
    
    print(f"\n📋 配置信息:")
    print(f"  模型路径: {model_path}")
    print(f"  缓存目录: {os.path.abspath(cache_dir)}")
    print(f"  设备: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    
    # 步骤 1: 检查缓存
    print(f"\n{'='*70}")
    print("步骤 1: 检查本地缓存")
    print(f"{'='*70}")
    
    cache_path = os.path.join(cache_dir, f"models--{model_path.replace('/', '--')}")
    if os.path.exists(cache_path):
        print(f"✅ 找到缓存目录: {cache_path}")
        
        # 查找权重文件
        weight_files = []
        for root, dirs, files in os.walk(cache_path):
            for file in files:
                if file.endswith(('.safetensors', '.bin')):
                    file_path = os.path.join(root, file)
                    size = os.path.getsize(file_path) / (1024**3)  # GB
                    weight_files.append((file, size))
        
        if weight_files:
            print(f"📦 找到 {len(weight_files)} 个权重文件:")
            for file, size in weight_files:
                print(f"   - {file}: {size:.2f} GB")
        else:
            print("⚠️  缓存目录存在但未找到权重文件")
    else:
        print(f"❌ 缓存目录不存在，需要从 Hugging Face 下载")
    
    # 步骤 2: 加载模型（这里会触发下载或使用缓存）
    print(f"\n{'='*70}")
    print("步骤 2: 加载模型权重")
    print(f"{'='*70}")
    print("⏳ 正在执行: Qwen2VLForConditionalGeneration.from_pretrained(...)")
    print("   这可能会:")
    print("   - 从 Hugging Face Hub 下载模型（如果缓存不存在）")
    print("   - 或直接从本地缓存加载（如果已下载）")
    
    start_time = time.time()
    
    try:
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_path,
            cache_dir=cache_dir,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        )
        
        load_time = time.time() - start_time
        print(f"✅ 模型加载完成！耗时: {load_time:.2f} 秒")
        
    except Exception as e:
        print(f"❌ 加载失败: {e}")
        return
    
    # 步骤 3: 显示模型信息
    print(f"\n{'='*70}")
    print("步骤 3: 模型信息")
    print(f"{'='*70}")
    
    # 计算模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"📊 模型统计:")
    print(f"  总参数量: {total_params / 1e9:.2f} B (十亿)")
    print(f"  可训练参数: {trainable_params / 1e9:.2f} B")
    print(f"  模型类型: {type(model).__name__}")
    
    # 步骤 4: 移动到设备
    print(f"\n{'='*70}")
    print("步骤 4: 移动到指定设备")
    print(f"{'='*70}")
    
    if torch.cuda.is_available():
        device = "cuda:0"
        print(f"⏳ 正在将模型移动到 {device}...")
        model = model.to(device)
        print(f"✅ 模型已移动到 {device}")
        
        # 显示显存使用
        if torch.cuda.is_available():
            memory_allocated = torch.cuda.memory_allocated(0) / (1024**3)
            memory_reserved = torch.cuda.memory_reserved(0) / (1024**3)
            print(f"💾 GPU 显存使用:")
            print(f"   已分配: {memory_allocated:.2f} GB")
            print(f"   已保留: {memory_reserved:.2f} GB")
    else:
        print("ℹ️  使用 CPU，无需移动")
    
    # 步骤 5: 设置评估模式
    print(f"\n{'='*70}")
    print("步骤 5: 设置模型为评估模式")
    print(f"{'='*70}")
    model.eval()
    print("✅ 模型已设置为评估模式（model.eval()）")
    
    print(f"\n{'='*70}")
    print("✅ 模型加载流程完成！")
    print(f"{'='*70}\n")
    
    return model


if __name__ == "__main__":
    # 获取项目根目录
    project_root = get_project_root()
    
    # 示例：加载 Qwen 模型
    model_path = "Qwen/Qwen2-VL-7B-Instruct"
    cache_dir = str(project_root / "pretrained_weights")
    
    print("⚠️  注意: 这个脚本会实际加载模型，需要大量显存和内存")
    print("⚠️  如果只是想查看缓存状态，请使用 check_model_cache.py\n")
    
    response = input("是否继续？(y/n): ")
    if response.lower() == 'y':
        model = visualize_loading_process(model_path, cache_dir)
        if model:
            # 清理
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    else:
        print("已取消")

