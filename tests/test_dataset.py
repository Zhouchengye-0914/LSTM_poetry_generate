import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from src.data import PoetryDataset


def test_dataset_output_shape():
    """测试 Dataset 输出形状"""
    vocab_size = 100
    embed_dim = 64
    w1 = np.random.randn(vocab_size, embed_dim).astype(np.float32)
    word_2_index = {chr(0x4e00 + i): i for i in range(vocab_size)}  # 汉字映射

    # 2 首 32 字的诗
    all_data = [chr(0x4e00 + i) * 32 for i in range(2)]

    dataset = PoetryDataset(w1, word_2_index, all_data)
    xs, ys = dataset[0]

    # xs: (31, 64), ys: (31,)
    assert xs.shape == (31, embed_dim), f"Expected (31, {embed_dim}), got {xs.shape}"
    assert ys.shape == (31,), f"Expected (31,), got {ys.shape}"
    assert len(dataset) == 2
    print("✓ test_dataset_output_shape passed")


def test_dataset_len():
    """测试 Dataset 长度"""
    vocab_size = 50
    embed_dim = 32
    w1 = np.random.randn(vocab_size, embed_dim).astype(np.float32)
    word_2_index = {chr(0x4e00 + i): i for i in range(vocab_size)}
    all_data = [chr(0x4e00) * 32] * 10

    dataset = PoetryDataset(w1, word_2_index, all_data)
    assert len(dataset) == 10
    print("✓ test_dataset_len passed")


if __name__ == "__main__":
    test_dataset_output_shape()
    test_dataset_len()
    print("\n✅ 所有数据集测试通过!")
