import torch
from torch.utils.data import Dataset


class PoetryDataset(Dataset):
    """诗歌数据集"""

    def __init__(self, w1, word_2_index, all_data):
        self.w1 = w1
        self.word_2_index = word_2_index
        self.all_data = all_data
        self.w1_tensor = torch.from_numpy(w1).float()

    def __getitem__(self, index):
        a_poetry = self.all_data[index]
        a_poetry_index = [self.word_2_index[i] for i in a_poetry]
        xs = a_poetry_index[:-1]
        ys = a_poetry_index[1:]
        xs_embedding = self.w1_tensor[xs]
        return xs_embedding, torch.tensor(ys, dtype=torch.long)

    def __len__(self):
        return len(self.all_data)
