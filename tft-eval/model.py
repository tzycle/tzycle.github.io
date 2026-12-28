"""Mạng kiểu NNUE: đặc trưng thưa -> cộng vector (accumulator) -> vài lớp nhỏ -> 8 hạng."""
import torch
from torch import nn


class BoardNet(nn.Module):
    def __init__(self, n_features, width=128, hidden=32):
        super().__init__()
        self.config = dict(n_features=n_features, width=width, hidden=hidden)
        self.ft = nn.EmbeddingBag(n_features, width, mode="sum")
        self.bias = nn.Parameter(torch.full((width,), 0.5))
        self.l1 = nn.Linear(width, hidden)
        self.l2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 8)
        nn.init.normal_(self.ft.weight, std=0.03)
        with torch.no_grad():
            self.l1.bias.fill_(0.5)
            self.l2.bias.fill_(0.5)

    def accumulate(self, idx, offsets):
        return self.bias + self.ft(idx, offsets)

    def update(self, acc, added=(), removed=()):
        """Đổi vài đặc trưng mà không cộng lại từ đầu, như NNUE làm sau mỗi nước đi."""
        w = self.ft.weight
        return acc + w[list(added)].sum(0) - w[list(removed)].sum(0)

    def head(self, acc):
        x = acc.clamp(0, 1)
        x = self.l1(x).clamp(0, 1)
        x = self.l2(x).clamp(0, 1)
        return self.out(x)

    def forward(self, idx, offsets):
        return self.head(self.accumulate(idx, offsets))


def collate(rows):
    """rows: list các list chỉ số đặc trưng -> (idx, offsets) cho EmbeddingBag."""
    lens = torch.tensor([0] + [len(r) for r in rows[:-1]])
    return torch.tensor([i for r in rows for i in r], dtype=torch.long), lens.cumsum(0)


def save(path, model, vocab, meta):
    torch.save({"config": model.config, "state": model.state_dict(), "vocab": vocab, "meta": meta}, path)


def restore(path):
    d = torch.load(path, map_location="cpu", weights_only=True)
    m = BoardNet(**d["config"])
    m.load_state_dict(d["state"])
    return m.eval(), d["vocab"], d["meta"]
