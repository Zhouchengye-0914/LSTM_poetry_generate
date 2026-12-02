import argparse

import torch

from src.utils import set_seed
from configs import Config
from src.train import train_model, generate_poetry_acrostic, generate_poetry_auto, load_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description="LSTM 五言与七言古诗生成")

    # 训练参数
    parser.add_argument("--batch_size", type=int,
                        help=f"批量大小 (默认: {Config.BATCH_SIZE})")
    parser.add_argument("--epochs", type=int,
                        help=f"训练轮数 (默认: {Config.EPOCHS})")
    parser.add_argument("--lr", type=float,
                        help=f"学习率 (默认: {Config.LR})")
    parser.add_argument("--hidden_num", type=int,
                        help=f"隐藏层维度 (默认: {Config.HIDDEN_NUM})")
    parser.add_argument("--embedding_num", type=int,
                        help=f"词向量维度 (默认: {Config.EMBEDDING_NUM})")
    parser.add_argument("--train_num", type=int,
                        help=f"训练诗歌数量 (默认: {Config.TRAIN_NUM})")

    # 数据类型
    parser.add_argument("--poetry_type", type=int, default=7, choices=[5, 7],
                        help="诗歌类型: 5=五言, 7=七言 (默认: 7)")
    # 模式
    parser.add_argument("--quick", action="store_true",
                        help="快速测试模式 (10 epochs, 500 首)")
    parser.add_argument("--no_amp", action="store_true",
                        help="禁用混合精度训练")
    parser.add_argument("--no_train", action="store_true",
                        help="跳过训练，仅加载已有模型生成")

    # 输出
    parser.add_argument("--sample", type=int, default=0, metavar="N",
                        help="生成 N 首随机古诗后退出 (不进入交互模式)")

    args = parser.parse_args()
    if args.sample < 0:
        parser.error("--sample 不能小于 0")
    return args


def main():
    args = parse_args()
    config = Config.to_dict(poetry_type=args.poetry_type, quick=args.quick)
    for name in ("batch_size", "epochs", "lr", "hidden_num", "embedding_num", "train_num"):
        value = getattr(args, name)
        if value is not None:
            config[name] = value
    config["use_amp"] = not args.no_amp
    poetry_len = 4 * (args.poetry_type + 1)
    cuda = torch.cuda.is_available()
    if cuda:
        torch.backends.cudnn.benchmark = True
    set_seed(42)

    # 打印环境信息
    print("=" * 60)
    print("  LSTM 五言与七言古诗生成")
    print("=" * 60)
    print(f"  设备: {'CUDA GPU' if cuda else 'CPU'}")
    if cuda:
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print(f"  诗歌类型: {'七言' if args.poetry_type == 7 else '五言'} ({poetry_len} 字符，含标点)")
    if args.quick:
        print("  模式: 快速测试")
    print("=" * 60, flush=True)

    # 训练或加载模型
    if args.no_train:
        model = load_checkpoint(None, config["checkpoint_file"], "cuda" if cuda else "cpu")
        if model is None:
            raise SystemExit(f"未找到已训练模型，请先训练：{config['checkpoint_file']}")
    else:
        model = train_model(config)

    # 生成
    if args.sample > 0:
        print(f"\n生成 {args.sample} 首古诗 (max_len={poetry_len}):\n")
        for i in range(1, args.sample + 1):
            poem = generate_poetry_auto(model, temperature=0.8, max_len=poetry_len, log_result=False)
            print(f"[{i}] {poem}")
    else:
        generate_poetry_acrostic(model, chars_per_line=args.poetry_type)


if __name__ == "__main__":
    main()
