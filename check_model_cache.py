"""
检查模型缓存和权重文件的工具脚本
用于查看模型权重是否已下载，以及存储位置
"""
import os
import yaml
from pathlib import Path
from huggingface_hub import snapshot_download, hf_hub_download
from transformers import AutoConfig


def get_project_root():
    """获取项目根目录"""
    # 获取当前脚本所在目录
    try:
        current_file = Path(__file__).resolve()
        project_root = current_file.parent
    except Exception as e:
        # 如果 __file__ 不可用，尝试从当前工作目录查找
        import os
        cwd = Path(os.getcwd())
        # 检查当前目录是否是项目根目录
        if (cwd / "configs" / "models.yaml").exists():
            project_root = cwd
        else:
            # 尝试查找项目根目录
            for parent in cwd.parents:
                if (parent / "configs" / "models.yaml").exists():
                    project_root = parent
                    break
            else:
                raise FileNotFoundError(
                    f"无法找到项目根目录。请确保在项目目录下运行此脚本。\n"
                    f"错误: {e}"
                )
    return project_root


def load_config():
    """加载模型配置"""
    project_root = get_project_root()
    config_path = project_root / "configs" / "models.yaml"
    
    # 添加调试信息
    print(f"🔍 调试信息:")
    print(f"   项目根目录: {project_root}")
    print(f"   配置文件路径: {config_path}")
    print(f"   配置文件存在: {config_path.exists()}")
    
    if not config_path.exists():
        # 尝试查找配置文件
        print(f"\n⚠️  配置文件不存在，尝试查找...")
        possible_paths = [
            Path("configs/models.yaml"),
            Path("../configs/models.yaml"),
            Path("./configs/models.yaml"),
        ]
        for path in possible_paths:
            if path.exists():
                print(f"   找到配置文件: {path.absolute()}")
                config_path = path.absolute()
                break
        else:
            raise FileNotFoundError(
                f"\n❌ 配置文件不存在: {config_path}\n"
                f"   请确保:\n"
                f"   1. 在项目根目录运行此脚本\n"
                f"   2. 配置文件 configs/models.yaml 存在\n"
                f"   3. 当前工作目录: {os.getcwd()}\n"
                f"   脚本位置: {Path(__file__).resolve()}"
            )
    
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def format_size(size_bytes):
    """格式化文件大小"""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} PB"


def check_model_cache(model_name, model_path, cache_dir):
    """检查单个模型的缓存状态"""
    print(f"\n{'='*60}")
    print(f"📦 检查模型: {model_name}")
    print(f"🔗 模型路径: {model_path}")
    print(f"{'='*60}")
    
    # 检查缓存目录
    cache_path = os.path.join(cache_dir, f"models--{model_path.replace('/', '--')}")
    
    if os.path.exists(cache_path):
        print(f"✅ 缓存目录存在: {cache_path}")
        
        # 查找权重文件
        weight_files = []
        for root, dirs, files in os.walk(cache_path):
            for file in files:
                if file.endswith(('.safetensors', '.bin', '.pt', '.pth')):
                    file_path = os.path.join(root, file)
                    size = os.path.getsize(file_path)
                    weight_files.append((file_path, size))
        
        if weight_files:
            print(f"\n📁 找到 {len(weight_files)} 个权重文件:")
            total_size = 0
            for file_path, size in weight_files:
                total_size += size
                rel_path = os.path.relpath(file_path, cache_dir)
                print(f"  - {rel_path}: {format_size(size)}")
            print(f"\n💾 总大小: {format_size(total_size)}")
        else:
            print("⚠️  未找到权重文件（可能正在下载或下载失败）")
    else:
        print(f"❌ 缓存目录不存在: {cache_path}")
        print("   模型尚未下载，首次运行时会自动下载")
    
    # 尝试获取模型信息
    try:
        print(f"\n🔍 尝试获取模型配置信息...")
        config = AutoConfig.from_pretrained(
            model_path,
            cache_dir=cache_dir,
            local_files_only=False  # 允许从网络获取
        )
        print(f"✅ 模型配置加载成功")
        print(f"   - 模型类型: {config.model_type if hasattr(config, 'model_type') else 'Unknown'}")
        print(f"   - 隐藏层大小: {config.hidden_size if hasattr(config, 'hidden_size') else 'Unknown'}")
    except Exception as e:
        print(f"⚠️  无法获取模型配置: {e}")


def main():
    """主函数"""
    print("🔍 模型权重缓存检查工具")
    print("="*60)
    
    # 获取项目根目录
    try:
        project_root = get_project_root()
    except Exception as e:
        print(f"❌ 错误: {e}")
        import sys
        sys.exit(1)
    
    # 加载配置
    try:
        cfg = load_config()
    except FileNotFoundError as e:
        print(f"\n{e}")
        import sys
        sys.exit(1)
    except Exception as e:
        print(f"❌ 加载配置失败: {e}")
        import traceback
        traceback.print_exc()
        import sys
        sys.exit(1)
    cache_dir = cfg.get('cache_dir', './pretrained_weights')
    
    # 如果是相对路径，转换为绝对路径
    if not os.path.isabs(cache_dir):
        cache_dir = str(project_root / cache_dir)
    
    print(f"\n📂 缓存目录: {cache_dir}")
    
    # 检查每个模型
    for model_name, model_cfg in cfg['models'].items():
        model_path = model_cfg['path']
        check_model_cache(model_name, model_path, cache_dir)
    
    print(f"\n{'='*60}")
    print("✅ 检查完成")
    print(f"{'='*60}\n")
    
    # 显示缓存目录总大小
    if os.path.exists(cache_dir):
        total_size = 0
        for root, dirs, files in os.walk(cache_dir):
            for file in files:
                file_path = os.path.join(root, file)
                try:
                    total_size += os.path.getsize(file_path)
                except:
                    pass
        print(f"💾 缓存目录总大小: {format_size(total_size)}")


if __name__ == "__main__":
    main()

