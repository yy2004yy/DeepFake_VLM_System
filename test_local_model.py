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

# 各模型需要检查的关键文件（至少检查 config.json，其余按模型类型补充）
MODEL_REQUIRED_FILES = {
    'qwen': ['config.json', 'model.safetensors.index.json', 'preprocessor_config.json'],
    'llava': ['config.json'],
    'internvl': ['config.json'],
    'videollama': ['config.json'],
    'cogvlm': ['config.json'],
    'minicpm': ['config.json'],
}

# 模型显示名称
MODEL_DISPLAY_NAMES = {
    'qwen': 'Qwen',
    'llava': 'LLaVA',
    'internvl': 'InternVL',
    'videollama': 'VideoLLaMA',
    'cogvlm': 'CogVLM',
    'minicpm': 'MiniCPM',
}


def _check_one_model(model_key: str, model_path: str, required_files: list) -> bool:
    """检查单个模型的路径和必要文件，返回是否通过。"""
    name = MODEL_DISPLAY_NAMES.get(model_key, model_key)
    print(f"\n📂 {name} 模型路径: {model_path}")
    if not os.path.exists(model_path):
        print(f"❌ 路径不存在，请检查配置")
        return False
    print(f"✅ 路径存在")
    print(f"✅ 是否为目录: {os.path.isdir(model_path)}")
    print(f"📋 检查必要文件:")
    all_exist = True
    for file in required_files:
        file_path = os.path.join(model_path, file)
        exists = os.path.exists(file_path)
        status = "✅" if exists else "❌"
        print(f"  {status} {file}: {exists}")
        if not exists:
            all_exist = False
    if all_exist:
        print(f"✅ {name} 必要文件都存在")
    else:
        print(f"❌ {name} 缺少必要文件，请检查模型下载是否完整")
    return all_exist


def test_config():
    """测试配置文件（所有模型）"""
    print("=" * 60)
    print("🔍 测试本地模型配置")
    print("=" * 60)
    
    # 加载配置
    config_path = Path(__file__).parent / "configs" / "models.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    
    all_ok = True
    for model_key in cfg['models']:
        model_cfg = cfg['models'][model_key]
        model_path = model_cfg['path']
        required = MODEL_REQUIRED_FILES.get(model_key, ['config.json'])
        if not _check_one_model(model_key, model_path, required):
            all_ok = False
    
    if all_ok:
        print(f"\n✅ 所有模型路径与必要文件检查通过！")
    else:
        print(f"\n❌ 部分模型配置或文件不完整，请检查上方输出")
    return all_ok


def test_handler_initialization():
    """测试所有模型处理器初始化（不加载模型）"""
    print("\n" + "=" * 60)
    print("🔍 测试模型处理器初始化")
    print("=" * 60)
    
    from src.models import (
        QwenHandler,
        LlavaHandler,
        InternVLHandler,
        VideoLLaMAHandler,
        CogVLMHandler,
        MiniCPMHandler,
    )
    handler_classes = {
        'qwen': QwenHandler,
        'llava': LlavaHandler,
        'internvl': InternVLHandler,
        'videollama': VideoLLaMAHandler,
        'cogvlm': CogVLMHandler,
        'minicpm': MiniCPMHandler,
    }
    
    config_path = Path(__file__).parent / "configs" / "models.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    
    all_ok = True
    for model_key, HandlerClass in handler_classes.items():
        name = MODEL_DISPLAY_NAMES.get(model_key, model_key)
        try:
            model_cfg = cfg['models'][model_key]
            print(f"\n📦 创建 {name} Handler 实例...")
            handler = HandlerClass(
                model_cfg['path'],
                model_cfg['device'],
                **cfg
            )
            print(f"✅ {name} 处理器初始化成功")
            print(f"  - 模型路径: {handler.model_path}")
            print(f"  - 设备: {handler.device}")
            print(f"  - 是否为本地路径: {os.path.exists(handler.model_path) and os.path.isdir(handler.model_path)}")
        except Exception as e:
            print(f"❌ {name} 处理器初始化失败: {e}")
            import traceback
            traceback.print_exc()
            all_ok = False
    
    return all_ok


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

