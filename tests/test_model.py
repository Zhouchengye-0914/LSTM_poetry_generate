import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from src.model import PoetryLSTM


def test_model_forward_shape():
    """测试 LSTM 模型前向传播输出形状"""
    vocab_size = 100
    embed_dim = 64
    hidden_dim = 64
    batch_size = 4
    seq_len = 31

    model = PoetryLSTM(vocab_size, embed_dim, hidden_dim, device="cpu")
    model.eval()

    x = torch.randn(batch_size, seq_len, embed_dim)
    pre, (h, c) = model(x)

    # pre 形状: (batch * seq, vocab_size)
    assert pre.shape == (batch_size * seq_len, vocab_size), \
        f"Expected {(batch_size * seq_len, vocab_size)}, got {pre.shape}"
    # h/c 形状: (num_layers, batch, hidden)
    assert h.shape == (2, batch_size, hidden_dim)
    assert c.shape == (2, batch_size, hidden_dim)
    print("✓ test_model_forward_shape passed")


def test_model_generation_mode():
    """测试单步生成模式（batch=1, seq=1）"""
    vocab_size = 100
    embed_dim = 64
    hidden_dim = 64

    model = PoetryLSTM(vocab_size, embed_dim, hidden_dim, device="cpu")
    model.eval()

    x = torch.randn(1, 1, embed_dim)
    pre, (h, c) = model(x)

    assert pre.shape == (1, vocab_size), \
        f"Expected (1, {vocab_size}), got {pre.shape}"
    print("✓ test_model_generation_mode passed")


def test_hidden_state_init():
    """测试隐藏状态初始化"""
    vocab_size = 100
    embed_dim = 64
    hidden_dim = 128

    model = PoetryLSTM(vocab_size, embed_dim, hidden_dim, device="cpu")
    h, c = model._init_hidden(4)

    assert h.shape == (2, 4, hidden_dim)
    assert c.shape == (2, 4, hidden_dim)
    assert h.sum() == 0.0  # 全零初始化
    print("✓ test_hidden_state_init passed")


if __name__ == "__main__":
    test_model_forward_shape()
    test_model_generation_mode()
    test_hidden_state_init()
    print("\n✅ 所有模型测试通过!")
