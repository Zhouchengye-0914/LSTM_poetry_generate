import os
import pickle
from gensim.models.word2vec import Word2Vec


def split_text(file="data/raw/poetry_7.txt", train_num=6000, output_file="data/processed/split_7.txt"):
    """将原始古诗文本转换为空格分隔格式（供Word2Vec训练）"""
    all_data = open(file, "r", encoding="utf-8").read()
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        split_data = " ".join(all_data)
        f.write(split_data)
    return split_data[:train_num * 64]


def train_vec(
    vector_size=128,
    split_file="data/processed/split_7.txt",
    org_file="data/raw/poetry_7.txt",
    train_num=6000,
    param_file="data/processed/word_vec.pkl"
):
    """训练Word2Vec词向量并缓存"""
    org_data = open(org_file, "r", encoding="utf-8").read().split("\n")[:train_num]

    if os.path.exists(split_file):
        all_data_split = open(split_file, "r", encoding="utf-8").read().split("\n")[:train_num]
    else:
        all_data_split = split_text(org_file, train_num, split_file).split("\n")[:train_num]

    if os.path.exists(param_file):
        print("📦 加载已有 Word2Vec 词向量缓存...")
        return org_data, pickle.load(open(param_file, "rb"))

    print("🔄 训练 Word2Vec 词向量...")
    models = Word2Vec(all_data_split, vector_size=vector_size, workers=4, min_count=1)
    os.makedirs(os.path.dirname(param_file), exist_ok=True)
    pickle.dump([models.syn1neg, models.wv.key_to_index, models.wv.index_to_key], open(param_file, "wb"))
    print("✓ Word2Vec 训练完成并缓存")
    return org_data, (models.syn1neg, models.wv.key_to_index, models.wv.index_to_key)
