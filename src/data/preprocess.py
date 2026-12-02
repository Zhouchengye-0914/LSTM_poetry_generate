import hashlib
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def split_text(file="data/raw/poetry_7.txt", train_num=6000, output_file="data/processed/split_7.txt"):
    """导出逐字空格分隔的古诗，返回前 train_num 首的分词文本。"""
    raw = Path(file).read_text(encoding="utf-8-sig")
    split_lines = [" ".join(line.strip()) for line in raw.splitlines() if line.strip()]
    output = Path(output_file)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(split_lines), encoding="utf-8")
    return "\n".join(split_lines[:train_num])


def _read_poems(path, train_num):
    if train_num < 1:
        raise ValueError("训练诗歌数量必须至少为 1")

    poems = []
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            poem = line.strip()
            if not poem:
                continue
            if len(poem) < 2:
                raise ValueError(f"语料 {path} 第 {line_number} 行必须至少有两个字符")
            if poems and len(poem) != len(poems[0]):
                raise ValueError(
                    f"语料 {path} 第 {line_number} 行有 {len(poem)} 个字符，"
                    f"应与第一首诗的 {len(poems[0])} 个字符一致"
                )
            poems.append(poem)
            if len(poems) == train_num:
                break
    if not poems:
        raise ValueError(f"语料 {path} 没有可用的诗歌")
    return poems


def _load_vectors(cache_path, cache_key, required_chars):
    try:
        with cache_path.open("rb") as stream:
            vectors = pickle.load(stream)
            saved_key = pickle.load(stream) if stream.peek(1) else None
    except (FileNotFoundError, EOFError, pickle.UnpicklingError):
        return None

    if saved_key is not None and (not isinstance(saved_key, dict) or saved_key != cache_key):
        return None
    if not isinstance(vectors, (tuple, list)) or len(vectors) != 3:
        return None

    weights, vocabulary, characters = vectors
    if not (
        isinstance(weights, np.ndarray)
        and isinstance(vocabulary, dict)
        and isinstance(characters, (list, tuple))
        and weights.shape == (len(characters), cache_key["vector_size"])
        and weights.dtype.kind == "f"
        and len(vocabulary) == len(characters)
        and required_chars.issubset(vocabulary)
        and all(
            isinstance(char, str) and vocabulary.get(char) == index
            for index, char in enumerate(characters)
        )
    ):
        return None
    return vectors


def _save_vectors(cache_path, vectors, cache_key):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=cache_path.parent, prefix=f".{cache_path.name}.", delete=False) as stream:
            temporary_path = Path(stream.name)
            # 保留首条记录的三项结构，供旧版迁移脚本读取。
            pickle.dump(vectors, stream, protocol=pickle.HIGHEST_PROTOCOL)
            pickle.dump(cache_key, stream, protocol=pickle.HIGHEST_PROTOCOL)
        temporary_path.replace(cache_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def train_vec(
    vector_size=128,
    split_file="data/processed/split_7.txt",
    org_file="data/raw/poetry_7.txt",
    train_num=6000,
    param_file="data/processed/word_vec.pkl"
):
    """为选定的定长诗歌训练和缓存字向量。"""
    if vector_size < 1:
        raise ValueError("词向量维度必须至少为 1")
    org_data = _read_poems(org_file, train_num)
    cache_path = Path(param_file)
    cache_key = {
        "corpus_sha256": hashlib.sha256("\n".join(org_data).encode("utf-8")).hexdigest(),
        "vector_size": vector_size,
    }

    if not Path(split_file).exists():
        split_text(org_file, train_num, split_file)

    vectors = _load_vectors(cache_path, cache_key, set("".join(org_data)))
    if vectors is not None:
        print("📦 加载已有 Word2Vec 词向量缓存...")
        return org_data, vectors

    from gensim.models import Word2Vec

    print("🔄 训练 Word2Vec 词向量...")
    model = Word2Vec([list(poem) for poem in org_data], vector_size=vector_size, workers=4, min_count=1)
    vectors = model.syn1neg, model.wv.key_to_index, model.wv.index_to_key
    _save_vectors(cache_path, vectors, cache_key)
    print("✓ Word2Vec 训练完成并缓存")
    return org_data, vectors
