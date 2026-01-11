"""
测试本地模型路径配置
验证模型是否能正常加载（不实际加载模型，只验证路径）
"""
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))

import yaml
import os

def test_config():
    """测试配置文件"""
    print("=" * 60)
    print("🔍 测试本地模型配置")
    print("=" * 60)
    
    # 加载配置
    config_path = Path(__file__).parent / "configs" / "models.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    
    # 获取qwen模型路径
    qwen_path = cfg['models']['qwen']['path']
    print(f"\n📂 Qwen模型路径: {qwen_path}")
    
    # 检查路径是否存在
    if os.path.exists(qwen_path):
        print(f"✅ 路径存在")
        print(f"✅ 是否为目录: {os.path.isdir(qwen_path)}")
        
        # 检查关键文件
        required_files = [
            'config.json',
            'model.safetensors.index.json',
            'preprocessor_config.json'
        ]
        
        print(f"\n📋 检查必要文件:")
        all_exist = True
        for file in required_files:
            file_path = os.path.join(qwen_path, file)
            exists = os.path.exists(file_path)
            status = "✅" if exists else "❌"
            print(f"  {status} {file}: {exists}")
            if not exists:
                all_exist = False
        
        if all_exist:
            print(f"\n✅ 所有必要文件都存在，模型配置正确！")
            return True
        else:
            print(f"\n❌ 缺少必要文件，请检查模型下载是否完整")
            return False
    else:
        print(f"❌ 路径不存在，请检查配置")
        return False


def test_handler_initialization():
    """测试处理器初始化（不加载模型）"""
    print("\n" + "=" * 60)
    print("🔍 测试模型处理器初始化")
    print("=" * 60)
    
    try:
        from src.models import QwenHandler
        import yaml
        
        # 加载配置
        config_path = Path(__file__).parent / "configs" / "models.yaml"
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        
        qwen_cfg = cfg['models']['qwen']
        
        # 创建处理器实例（不加载模型）
        print(f"\n📦 创建QwenHandler实例...")
        handler = QwenHandler(
            qwen_cfg['path'],
            qwen_cfg['device'],
            **cfg
        )
        
        print(f"✅ 处理器初始化成功")
        print(f"  - 模型路径: {handler.model_path}")
        print(f"  - 设备: {handler.device}")
        print(f"  - 是否为本地路径: {os.path.exists(handler.model_path) and os.path.isdir(handler.model_path)}")
        
        return True
        
    except Exception as e:
        print(f"❌ 处理器初始化失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("\n🧪 开始测试本地模型配置\n")
    
    # 测试1: 配置文件
    config_ok = test_config()
    
    # 测试2: 处理器初始化
    if config_ok:
        handler_ok = test_handler_initialization()
    else:
        handler_ok = False
        print("\n⚠️ 跳过处理器初始化测试（配置文件有问题）")
    
    # 总结
    print("\n" + "=" * 60)
    print("📊 测试总结")
    print("=" * 60)
    print(f"配置文件: {'✅ 通过' if config_ok else '❌ 失败'}")
    print(f"处理器初始化: {'✅ 通过' if handler_ok else '❌ 失败'}")
    
    if config_ok and handler_ok:
        print("\n✅ 所有测试通过！可以尝试运行 quick_demo.py 或 main_eval.py")
    else:
        print("\n❌ 部分测试失败，请检查配置和模型文件")

