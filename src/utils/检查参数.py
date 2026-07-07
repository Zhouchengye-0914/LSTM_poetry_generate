import torch
import pickle

# 加载你的word_vec.pkl模型
with open('word_vec.pkl', 'rb') as f:
    model = pickle.load(f)

# 计算参数数量
def count_parameters(model):
    return sum(p.numel() for p in model.parameters())

# 打印参数数量
print(f"模型参数数量: {count_parameters(model)}")