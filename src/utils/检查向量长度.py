import pickle

# 假设你的 .pkl 文件名为 'data.pkl'，并且它包含一个名为 'vectors' 的列表，列表中的每个元素都是一个向量
file_path = 'word_vec.pkl'

# 加载 .pkl 文件
with open(file_path, 'rb') as file:
    vectors = pickle.load(file)

# 打印向量的数量
print(f"向量的数量: {len(vectors)}")

# 打印每个向量的长度
for i, vector in enumerate(vectors):
    print(f"向量 {i} 的长度: {len(vector)}")
