import torch
from torch.utils.data import Dataset


class PoetryDataset(Dataset):
    """诗歌数据集"""

    def __init__(self, w1, word_2_index, all_data, *, return_indices=False):
        token_ids = torch.tensor(
            [word_2_index[char] for poem in all_data for char in poem], dtype=torch.long
        )
        self.poem_ids = token_ids.split([len(poem) for poem in all_data])
        self.w1_tensor = None if return_indices else torch.from_numpy(w1).float()

    def __getitem__(self, index):
        poem_ids = self.poem_ids[index]
        inputs = poem_ids[:-1]
        if self.w1_tensor is not None:
            inputs = self.w1_tensor.index_select(0, inputs)
        return inputs, poem_ids[1:]

    def __len__(self):
        return len(self.poem_ids)
