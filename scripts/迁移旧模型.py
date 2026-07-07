"""
迁移脚本：将旧 pickle 格式模型转换为新的 torch.save 格式（自包含，不依赖原模块）
"""
import pickle
import torch
import torch.nn as nn
import numpy as np
import os
import sys

# 确保项目根目录在 sys.path 中
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

OLD_FILE = "checkpoints/Poetry_Model_lstm_model.pkl"
NEW_FILE = "checkpoints/model_checkpoint.pt"
VEC_FILE = "data/processed/word_vec.pkl"


def migrate():
    if not os.path.exists(OLD_FILE):
        print(f"⚠ 未找到旧模型: {OLD_FILE}")
        return

    if os.path.exists(NEW_FILE):
        print(f"⚠ 新模型已存在: {NEW_FILE}")
        overwrite = input("覆盖? (y/n): ").strip().lower()
        if overwrite != 'y':
            return

    print(f"📦 加载 Word2Vec 数据...")
    w1, word_2_index, index_2_word = pickle.load(open(VEC_FILE, "rb"))

    print(f"📦 加载旧模型: {OLD_FILE}")
    old_model = None

    # 尝试 pickle 加载
    try:
        old_model = pickle.load(open(OLD_FILE, "rb"))
        print("  ✓ pickle 加载成功")
    except Exception as e:
        print(f"  ⚠ pickle 加载失败: {e}")

    # 如果 pickle 不行，用 best_model.pt + word_vec 数据手动重构
    if old_model is None or not hasattr(old_model, 'state_dict'):
        print("  从 best_model.pt + word_vec 重构...")
        from src.model import PoetryLSTM

        state_dict = torch.load("checkpoints/best_model.pt", map_location="cpu")

        word_size, embedding_num = w1.shape
        hidden_num = state_dict['linear.weight'].shape[1]

        model = PoetryLSTM(word_size, embedding_num, hidden_num, device="cpu")
        model.register_buffer("w1_tensor", torch.from_numpy(w1).float())

        # 移除 _orig_mod 前缀 (torch.compile 产生的)
        cleaned = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
        model.load_state_dict(cleaned, strict=False)
    else:
        # 从旧 pickle 模型提取
        word_size = old_model.word_size
        embedding_num = old_model.embedding_num
        hidden_num = old_model.hidden_num

        from src.model import PoetryLSTM
        model = PoetryLSTM(word_size, embedding_num, hidden_num, device="cpu")
        model.register_buffer("w1_tensor", torch.from_numpy(w1).float())

        cleaned = {k.replace("_orig_mod.", ""): v for k, v in old_model.state_dict().items()}
        model.load_state_dict(cleaned, strict=False)

        model.loss_values = getattr(old_model, "loss_values", [])
        model.perplexity_values = getattr(old_model, "perplexity_values", [])
        model.val_loss_values = getattr(old_model, "val_loss_values", [])

    print(f"🔄 保存为新格式: {NEW_FILE}")
    torch.save({
        "model_state_dict": model.state_dict(),
        "word_2_index": word_2_index,
        "index_2_word": index_2_word,
        "w1": w1,
        "word_size": w1.shape[0],
        "embedding_num": embedding_num,
        "hidden_num": hidden_num,
        "loss_values": getattr(model, "loss_values", []),
        "perplexity_values": getattr(model, "perplexity_values", []),
        "val_loss_values": getattr(model, "val_loss_values", []),
    }, NEW_FILE)

    print(f"✓ 迁移完成!")
    print(f"  词表大小: {w1.shape[0]}, 向量维度: {w1.shape[1]}, Hidden: {hidden_num}")
    steps = len(getattr(model, "loss_values", []))
    if steps > 0:
        print(f"  训练步数: {steps}")
    print(f"\n现在可以运行: python main.py --no_train --sample 3")


if __name__ == "__main__":
    migrate()
