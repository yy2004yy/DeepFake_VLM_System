"""
简单的 Qwen 模型测试脚本
用于快速验证 Qwen 模型是否能正常加载和运行
"""
import sys
from pathlib import Path
import yaml

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from src.models import QwenHandler


def test_qwen_model():
    """测试 Qwen 模型"""
    print("="*70)
    print("🚀 Qwen 模型部署测试")
    print("="*70)
    
    # 1. 加载配置
    print("\n📋 步骤 1: 加载配置...")
    try:
        # 获取项目根目录
        project_root = Path(__file__).resolve().parent
        config_path = project_root / "configs" / "models.yaml"
        
        if not config_path.exists():
            raise FileNotFoundError(
                f"配置文件不存在: {config_path}\n"
                f"请确保在项目根目录运行此脚本。"
            )
        
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        print("✅ 配置加载成功")
    except Exception as e:
        print(f"❌ 配置加载失败: {e}")
        return False
    
    # 2. 获取 Qwen 配置
    if 'qwen' not in cfg['models']:
        print("❌ 配置文件中未找到 qwen 模型配置")
        return False
    
    qwen_cfg = cfg['models']['qwen']
    print(f"   模型路径: {qwen_cfg['path']}")
    print(f"   设备: {qwen_cfg['device']}")
    
    # 3. 检查依赖
    print("\n📋 步骤 2: 检查依赖...")
    try:
        import torch
        print(f"✅ PyTorch 版本: {torch.__version__}")
        print(f"   CUDA 可用: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"   GPU 数量: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
    except ImportError:
        print("❌ PyTorch 未安装，请先安装: pip install torch")
        return False
    
    try:
        # 新版 transformers 使用 Qwen2VLForConditionalGeneration，不再提供 AutoModelForVision2Seq
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        print("✅ Transformers 库已安装（Qwen2-VL）")
    except ImportError as e:
        print("❌ Transformers 未安装或版本过旧，请安装/升级: pip install --upgrade transformers")
        print(f"   详情: {e}")
        return False
    
    # 4. 创建处理器
    print("\n📋 步骤 3: 创建模型处理器...")
    try:
        handler = QwenHandler(
            qwen_cfg['path'],
            qwen_cfg['device'],
            **cfg
        )
        print("✅ 模型处理器创建成功")
    except Exception as e:
        print(f"❌ 创建处理器失败: {e}")
        return False
    
    # 5. 加载模型（这一步会下载模型，需要时间）
    print("\n📋 步骤 4: 加载模型...")
    print("   ⚠️  首次运行会从 Hugging Face 下载模型（约 14GB），请耐心等待...")
    print("   ⚠️  如果已下载，会直接从缓存加载")
    
    try:
        handler.load_model()
        print("✅ 模型加载成功！")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 6. 检查是否有测试视频
    print("\n📋 步骤 5: 检查测试视频...")
    # test_video = "data/test_videos/test.mp4"
    test_video = "/data1/yangye/dataset/_My_Test/video/WRA_PaulRyan1_001.mp4"
    test_video_path = Path(test_video)
    
    if test_video_path.exists():
        print(f"✅ 找到测试视频: {test_video}")
        print("\n📋 步骤 6: 测试推理...")
        
        try:
            prompt = "Is this video a DeepFake? Answer: Real or Fake"
            print(f"   Prompt: {prompt}")
            print("   ⏳ 正在推理（可能需要一些时间）...")
            
            response = handler.generate_response(test_video, prompt)
            
            print(f"\n{'='*70}")
            print("✅ 推理成功！")
            print(f"{'='*70}")
            print(f"📊 模型回答:")
            print(f"{response}")
            print(f"{'='*70}\n")
            
        except Exception as e:
            print(f"❌ 推理失败: {e}")
            import traceback
            traceback.print_exc()
    else:
        print(f"⚠️  未找到测试视频: {test_video}")
        print("   请将测试视频放到 data/test_videos/ 目录下")
        print("   跳过推理测试")
    
    # 7. 清理
    print("\n📋 步骤 7: 清理资源...")
    try:
        handler.unload_model()
        print("✅ 资源清理完成")
    except:
        pass
    
    print("\n" + "="*70)
    print("✅ Qwen 模型部署测试完成！")
    print("="*70)
    
    return True


if __name__ == "__main__":
    success = test_qwen_model()
    if not success:
        print("\n❌ 测试失败，请检查错误信息并修复问题")
        sys.exit(1)
    else:
        print("\n🎉 恭喜！Qwen 模型部署成功！")

