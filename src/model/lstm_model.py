import torch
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

        self._compiled = False

    def maybe_compile(self):
        """尝试使用torch.compile加速"""
        if self._compiled:
            return
        if hasattr(torch, 'compile') and self.device == "cuda":
            try:
                print("⚡ 启用 torch.compile 加速...")
                self.lstm = torch.compile(self.lstm, mode="reduce-overhead")
                self._compiled = True
            except Exception as e:
                print(f"⚠ torch.compile 不可用: {e}")

    def _init_hidden(self, batch_size):
        return (
            torch.zeros(2, batch_size, self.hidden_num, device=self.device, dtype=torch.float32),
            torch.zeros(2, batch_size, self.hidden_num, device=self.device, dtype=torch.float32)
        )

    def forward(self, xs_embedding, h_0=None, c_0=None):
        batch_size = xs_embedding.shape[0]
        if h_0 is None or c_0 is None:
            h_0, c_0 = self._init_hidden(batch_size)

        if xs_embedding.device != self.device:
            xs_embedding = xs_embedding.to(self.device, non_blocking=True)

        hidden, (h_0, c_0) = self.lstm(xs_embedding, (h_0, c_0))
        hidden_drop = self.dropout(hidden)
        hidden_flatten = self.flatten(hidden_drop)
        pre = self.linear(hidden_flatten)

        return pre, (h_0, c_0)
