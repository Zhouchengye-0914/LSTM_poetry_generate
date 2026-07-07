"""
快速训练脚本 - 使用优化后的参数进行训练
"""
import torch
import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

from configs import Config
from src.utils import set_seed
from src.train import train_model, generate_poetry_auto, generate_poetry_acrostic

torch.backends.cudnn.benchmark = True
torch.backends.cudnn.enabled = True
set_seed(42)


def main():
    print("=" * 60)
    print("GPU 检测")
    print("=" * 60)
    if torch.cuda.is_available():
        print(f"✓ CUDA可用!")
        print(f"  GPU数量: {torch.cuda.device_count()}")
        print(f"  当前GPU: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA版本: {torch.version.cuda}")
    else:
        print("✗ CUDA不可用，将使用CPU训练")
    print("=" * 60)

    # 快速测试参数（用于快速验证代码是否正常运行）
    quick_params = Config.to_dict().copy()
    quick_params.update({
        "batch_size": 32,
        "epochs": 10,
        "lr": 0.002,
        "hidden_num": 128,
        "embedding_num": 128,
        "train_num": 500
    })

    # 完整训练参数
    full_params = Config.to_dict()

    print("\n请选择训练模式:")
    print("1. 快速测试 (10 epochs, 500首诗歌) - 约2-5分钟")
    print("2. 完整训练 (100 epochs, 5000首诗歌) - 约30-60分钟")
    print("3. 自定义参数")

    choice = input("\n请输入选择 (1/2/3): ").strip()

    if choice == "1":
        params = quick_params
        print("\n使用快速测试参数...")
    elif choice == "2":
        params = full_params
        print("\n使用完整训练参数...")
    elif choice == "3":
        print("\n自定义参数设置:")
        train_num = int(input("训练诗歌数量 (500-6000): ").strip() or "3000")
        epochs = int(input("训练轮数 (10-200): ").strip() or "50")
        hidden_num = int(input("隐藏层大小 (128/256/512): ").strip() or "256")
        batch_size = int(input("批量大小 (32/64/128): ").strip() or "64")

        params = Config.to_dict().copy()
        params.update({
            "batch_size": batch_size,
            "epochs": epochs,
            "hidden_num": hidden_num,
            "train_num": int(train_num)
        })
    else:
        print("无效选择，使用快速测试参数")
        params = quick_params

    # 打印配置
    print("\n" + "=" * 60)
    print("训练配置")
    print("=" * 60)
    for key, value in params.items():
        if key != "optimizer":
            print(f"  {key}: {value}")
        else:
            print(f"  {key}: {value.__name__}")
    print("=" * 60)

    # 开始训练
    print("\n开始训练...\n")
    model = train_model(params)

    # 训练完成后测试
    print("\n训练完成！开始测试...")
    print("=" * 60)

    # 自动生成几首诗歌
    print("\n自动生成诗歌示例:")
    for i in range(3):
        print(f"\n诗歌 {i+1}:")
        generate_poetry_auto(model)

    # 藏头诗测试
    print("\n" + "=" * 60)
    print("藏头诗测试")
    print("=" * 60)
    generate_poetry_acrostic(model)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n训练被用户中断")
    except Exception as e:
        print(f"\n发生错误: {e}")
        import traceback
        traceback.print_exc()
