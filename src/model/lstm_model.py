import torch.nn as nn


class PoetryLSTM(nn.Module):
    """LSTM诗歌生成模型"""

    def __init__(self, word_size, embedding_num, hidden_num, dropout=0.3, device="cpu"):
        super().__init__()
        self.word_size = word_size
        self.embedding_num = embedding_num
        self.hidden_num = hidden_num
        self.device = device

        self.lstm = nn.LSTM(
            input_size=embedding_num,
            hidden_size=hidden_num,
            batch_first=True,
            num_layers=2,
            bidirectional=False,
            dropout=0.0
        )
        self.dropout = nn.Dropout(dropout)
        self.flatten = nn.Flatten(0, 1)
        self.linear = nn.Linear(hidden_num, word_size)
        self.cross_entropy = nn.CrossEntropyLoss()

    def _init_hidden(self, batch_size):
        shape = (self.lstm.num_layers, batch_size, self.lstm.hidden_size)
        weight = self.lstm.weight_ih_l0
        return weight.new_zeros(shape), weight.new_zeros(shape)

    def forward(self, xs_embedding, h_0=None, c_0=None):
        device = self.lstm.weight_ih_l0.device
        if xs_embedding.device != device:
            xs_embedding = xs_embedding.to(device, non_blocking=True)

        state = (h_0, c_0) if h_0 is not None and c_0 is not None else None
        hidden, state = self.lstm(xs_embedding, state)
        hidden_drop = self.dropout(hidden)
        hidden_flatten = self.flatten(hidden_drop)
        return self.linear(hidden_flatten), state
