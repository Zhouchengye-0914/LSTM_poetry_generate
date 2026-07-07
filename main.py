import argparse
import torch
import warnings
from src.utils import set_seed
from configs import Config
from src.train import train_model, generate_poetry_acrostic, generate_poetry_auto, load_checkpoint

warnings.filterwarnings("ignore", category=FutureWarning)

torch.backends.cudnn.benchmark = True
torch.backends.cudnn.enabled = True
set_seed(42)


def parse_args():
    parser = argparse.ArgumentParser(description="LSTM 七言古诗生成 — GPU 优化版")

    # 训练参数
    parser.add_argument("--batch_size", type=int, default=Config.BATCH_SIZE,
                        help=f"批量大小 (默认: {Config.BATCH_SIZE})")
    parser.add_argument("--epochs", type=int, default=Config.EPOCHS,
                        help=f"训练轮数 (默认: {Config.EPOCHS})")
    parser.add_argument("--lr", type=float, default=Config.LR,
                        help=f"学习率 (默认: {Config.LR})")
    parser.add_argument("--hidden_num", type=int, default=Config.HIDDEN_NUM,
                        help=f"隐藏层维度 (默认: {Config.HIDDEN_NUM})")
    parser.add_argument("--embedding_num", type=int, default=Config.EMBEDDING_NUM,
                        help=f"词向量维度 (默认: {Config.EMBEDDING_NUM})")
    parser.add_argument("--train_num", type=int, default=Config.TRAIN_NUM,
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

    return parser.parse_args()


def main():
    args = parse_args()
    config = Config.to_dict()

    # 用命令行参数覆盖配置
    poetry_len = 32 if args.poetry_type == 7 else 20
    poetry_file = "data/raw/poetry_7.txt" if args.poetry_type == 7 else "data/raw/poetry_5.txt"
    split_file = "data/processed/split_7.txt" if args.poetry_type == 7 else "data/processed/split_5.txt"
    vec_file = "data/processed/word_vec.pkl" if args.poetry_type == 7 else "data/processed/word_vec_5.pkl"
    checkpoint_file = "checkpoints/model_checkpoint.pt" if args.poetry_type == 7 else "checkpoints/model_checkpoint_5.pt"
    best_model_file = "checkpoints/best_model.pt" if args.poetry_type == 7 else "checkpoints/best_model_5.pt"

    config.update({
        "batch_size": args.batch_size,
        "epochs": 10 if args.quick else args.epochs,
        "lr": args.lr,
        "hidden_num": args.hidden_num,
        "embedding_num": args.embedding_num,
        "train_num": 500 if args.quick else args.train_num,
        "use_amp": not args.no_amp,
        "data_path": poetry_file,
        "split_file": split_file,
        "vec_file": vec_file,
        "checkpoint_file": checkpoint_file,
        "best_model_file": best_model_file,
    })

    # 打印环境信息
    print("=" * 60)
    print("  LSTM 七言古诗生成 — GPU 优化版")
    print("=" * 60)
    print(f"  设备: {'CUDA GPU' if torch.cuda.is_available() else 'CPU'}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print(f"  混合精度 (AMP): {'开启' if config['use_amp'] and torch.cuda.is_available() else '关闭'}")
    print(f"  诗歌类型: {'七言' if args.poetry_type == 7 else '五言'} ({poetry_len}字)")
    print(f"  训练样本数: {config['train_num']}")
    print(f"  Batch Size: {config['batch_size']}")
    print(f"  Epochs: {config['epochs']}")
    if args.quick:
        print(f"  模式: 快速测试")
    print("=" * 60)

    # 训练或加载模型
    if args.no_train:
        import os
        device = "cuda" if torch.cuda.is_available() else "cpu"
        from src.data import train_vec
        from src.model import PoetryLSTM
        all_data, (w1, word_2_index, index_2_word) = train_vec(
            vector_size=config["embedding_num"],
            org_file=config["data_path"],
            train_num=config["train_num"],
            param_file=config["vec_file"],
            split_file=config["split_file"]
        )
        model = PoetryLSTM(w1.shape[0], config["embedding_num"], config["hidden_num"], device=device)
        model.register_buffer("w1_tensor", torch.from_numpy(w1).float())
        model = load_checkpoint(model, config["checkpoint_file"], device)
        if model is None:
            print("⚠ 未找到已训练模型，请先训练")
            return
        model.device = device
        model.to(device)
        print("📦 已加载已有模型")
    else:
        model = train_model(config)

    # 生成
    if args.sample > 0:
        print(f"\n生成 {args.sample} 首古诗 (max_len={poetry_len}):\n")
        for i in range(args.sample):
            print(f"[{i+1}] ", end="")
            generate_poetry_auto(model, temperature=0.8, max_len=poetry_len)
    else:
        generate_poetry_acrostic(model, chars_per_line=7 if args.poetry_type == 7 else 5)


if __name__ == "__main__":
    main()
