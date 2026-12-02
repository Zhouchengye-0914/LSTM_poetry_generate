import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch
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


def test_hidden_state_follows_model_dtype():
    model = PoetryLSTM(8, 4, 4).double()
    h, c = model._init_hidden(1)

    assert h.dtype == c.dtype == torch.float64
    logits, _ = model(torch.zeros(1, 1, 4, dtype=torch.float64))
    assert logits.dtype == torch.float64


@pytest.fixture
def generation_model():
    model = PoetryLSTM(4, 4, 4)
    model.index_2_word = list("春江花月")
    model.word_2_index = {word: i for i, word in enumerate(model.index_2_word)}
    model.register_buffer("w1_tensor", torch.eye(4))
    return model


def test_automatic_generation_restores_evaluation_mode(generation_model, caplog):
    from src.train import generate_poetry_auto

    generation_model.eval()
    result = generate_poetry_auto(generation_model, temperature=0.8, max_len=3)

    assert not generation_model.training
    assert len(result) == 3
    assert set(result) <= set(generation_model.index_2_word)
    assert result in caplog.messages


def test_acrostic_reprompts_and_batches_lines(generation_model, monkeypatch, caplog):
    from src.train import generate_poetry_acrostic

    answers = iter(["春江", "", "春江花月"])

    def read_input(_prompt):
        try:
            return next(answers)
        except StopIteration:
            raise EOFError from None

    batches = []
    generation_model.register_forward_pre_hook(
        lambda model, args: batches.append((model.training, args[0].shape[0]))
    )
    monkeypatch.setattr("builtins.input", read_input)

    generate_poetry_acrostic(generation_model, chars_per_line=5)

    poems = [message for message in caplog.messages if len(message) == 24]
    assert len(poems) == 2
    assert poems[1][::6] == "春江花月"
    assert poems[1][5::6] == "，。，。"
    assert batches == [(False, 1)] * 23 + [(False, 4)] * 4
    assert generation_model.training


if __name__ == "__main__":
    test_model_forward_shape()
    test_model_generation_mode()
    test_hidden_state_init()
    print("\n✅ 所有模型测试通过!")
