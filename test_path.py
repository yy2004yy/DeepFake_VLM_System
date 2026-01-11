"""
测试路径解析是否正确
"""
import os
from pathlib import Path

print("="*60)
print("路径测试")
print("="*60)

print(f"\n当前工作目录: {os.getcwd()}")
print(f"脚本位置: {Path(__file__).resolve()}")
print(f"脚本所在目录: {Path(__file__).resolve().parent}")

config_path = Path(__file__).resolve().parent / "configs" / "models.yaml"
print(f"\n配置文件路径: {config_path}")
print(f"配置文件存在: {config_path.exists()}")

if config_path.exists():
    print("✅ 路径解析正确！")
else:
    print("❌ 路径解析有问题")
    # 尝试其他路径
    alt_paths = [
        Path("configs/models.yaml"),
        Path("./configs/models.yaml"),
        Path("../configs/models.yaml"),
    ]
    for path in alt_paths:
        abs_path = path.resolve()
        print(f"   尝试: {abs_path} -> {abs_path.exists()}")

