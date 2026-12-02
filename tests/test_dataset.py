import sys
import os
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from src.data import PoetryDataset, train_vec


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


def test_dataset_returns_shifted_character_ids():
    vectors = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32)
    vocabulary = {"山": 0, "月": 1, "。": 2}

    inputs, targets = PoetryDataset(vectors, vocabulary, ["山月。"], return_indices=True)[0]
    assert inputs.tolist() == [0, 1]
    assert targets.tolist() == [1, 2]

    embeddings, targets = PoetryDataset(vectors, vocabulary, ["山月。"])[0]
    assert embeddings.tolist() == [[1, 2], [3, 4]]
    assert targets.tolist() == [1, 2]


def test_cold_cache_covers_complete_selected_poems():
    with TemporaryDirectory() as folder:
        raw = Path(folder) / "poems.txt"
        first, second = "春" * 31 + "。", "秋" * 31 + "月"
        raw.write_text(f"{first}\n{second}\n", encoding="utf-8")
        split = raw.with_name("split.txt")
        cache = raw.with_suffix(".pkl")

        poems, (vectors, vocabulary, _) = train_vec(3, split, raw, 2, cache)
        assert poems == [first, second]
        assert set(vocabulary) == {"春", "。", "秋", "月"}
        assert vectors.shape == (4, 3)
        with cache.open("rb") as stream:
            _, legacy_vocabulary, _ = pickle.load(stream)
        assert legacy_vocabulary == vocabulary

        raw.write_text(f"{first}\n\n{'月' * 31}秋\n", encoding="utf-8")
        poems, (_, updated_vocabulary, _) = train_vec(3, split, raw, 2, cache)
        assert poems == [first, "月" * 31 + "秋"]
        assert updated_vocabulary["月"] < updated_vocabulary["秋"]


def test_reuses_compatible_legacy_cache_and_rebuilds_wrong_dimension():
    with TemporaryDirectory() as folder:
        raw = Path(folder) / "poems.txt"
        raw.write_text("山月。\n", encoding="utf-8")
        split = raw.with_name("split.txt")
        cache = raw.with_suffix(".pkl")
        vectors = np.full((3, 2), 42.0, dtype=np.float32)
        with cache.open("wb") as stream:
            pickle.dump([vectors, {"山": 0, "月": 1, "。": 2}, ["山", "月", "。"]], stream)

        _, (cached_vectors, _, _) = train_vec(2, split, raw, 1, cache)
        np.testing.assert_array_equal(cached_vectors, vectors)

        _, (rebuilt_vectors, _, _) = train_vec(3, split, raw, 1, cache)
        assert rebuilt_vectors.shape == (3, 3)


def test_reports_inconsistent_poem_length_with_line_number():
    with TemporaryDirectory() as folder:
        raw = Path(folder) / "poems.txt"
        raw.write_text("山月。\n\n风。\n", encoding="utf-8")
        with np.testing.assert_raises_regex(ValueError, "第 3 行"):
            train_vec(2, raw.with_name("split.txt"), raw, 2, raw.with_suffix(".pkl"))


if __name__ == "__main__":
    test_dataset_output_shape()
    test_dataset_len()
    test_dataset_returns_shifted_character_ids()
    test_cold_cache_covers_complete_selected_poems()
    test_reuses_compatible_legacy_cache_and_rebuilds_wrong_dimension()
    test_reports_inconsistent_poem_length_with_line_number()
    print("\n✅ 所有数据集测试通过!")
