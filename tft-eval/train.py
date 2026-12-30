"""Huấn luyện mạng chấm đội hình và so với các mốc đơn giản."""
import argparse
import copy
import time

import torch
import torch.nn.functional as F

from common import build_vocab, encode, load, simple_stats, split
from model import BoardNet, collate, save

PLACES = torch.arange(1, 9, dtype=torch.float)


def tensors(games, vocab):
    boards = [b for g in games for b in g["boards"]]
    return ([encode(b, vocab) for b in boards],
            torch.tensor([b["place"] - 1 for b in boards]),
            torch.tensor([simple_stats(b) for b in boards], dtype=torch.float))


@torch.no_grad()
def predict(model, rows, size=4096):
    model.eval()
    return torch.cat([model(*collate(rows[i:i + size])) for i in range(0, len(rows), size)]).log_softmax(1)


def fit_baseline(x, y):
    """Hồi quy logistic trên cấp, giá trị đội hình và số trang bị."""
    mu, sd = x.mean(0), x.std(0).clamp_min(1e-6)
    f = lambda v: torch.cat([(v - mu) / sd, ((v - mu) / sd) ** 2], 1)
    lin = torch.nn.Linear(6, 8)
    opt = torch.optim.LBFGS(lin.parameters(), max_iter=200, line_search_fn="strong_wolfe")

    def step():
        opt.zero_grad()
        loss = F.cross_entropy(lin(f(x)), y) + 1e-4 * lin.weight.square().sum()
        loss.backward()
        return loss

    opt.step(step)
    return lambda v: lin(f(v)).detach().log_softmax(1)


def report(name, logp, y):
    """In log loss, sai số hạng, tỉ lệ xếp đúng cặp cùng trận và độ lệch xác suất top 4."""
    p = logp.exp()
    ev = p @ PLACES
    e, t = ev.view(-1, 8), y.view(-1, 8)
    i, j = torch.triu_indices(8, 8, 1)
    d = (e[:, i] - e[:, j]) * (t[:, i] - t[:, j]).sign()
    pair = ((d > 0).float() + 0.5 * (d == 0).float()).mean()
    top4, hit = p[:, :4].sum(1), (y < 4).float()
    b = (top4 * 10).long().clamp(max=9)
    ece = sum((top4[b == k].mean() - hit[b == k].mean()).abs() * (b == k).float().mean() for k in b.unique())
    nll = F.nll_loss(logp, y)
    print(f"{name:<28}{nll:>9.4f}{(ev - y - 1).abs().mean():>12.3f}{pair * 100:>13.1f}%{ece * 100:>14.1f}%")
    return nll.item()


def gain_interval(a, b, y, n=2000):
    """Khoảng 95% của mức giảm log loss (a trừ b), lấy mẫu lại theo trận."""
    d = (F.nll_loss(a, y, reduction="none") - F.nll_loss(b, y, reduction="none")).view(-1, 8).mean(1)
    g = torch.Generator().manual_seed(0)
    m = torch.stack([d[torch.randint(len(d), (len(d),), generator=g)].mean() for _ in range(n)])
    return d.mean().item(), m.quantile(0.025).item(), m.quantile(0.975).item()


def train(tr, va, n_features, width=128, lr=2e-3, decay=0.05, batch=512, epochs=40, patience=4, seed=0, log=print):
    torch.manual_seed(seed)
    model = BoardNet(n_features, width)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)
    rows, y, _ = tr
    best, best_state, bad = float("inf"), None, 0
    for ep in range(1, epochs + 1):
        model.train()
        total = 0.0
        for ix in torch.randperm(len(rows)).split(batch):
            opt.zero_grad()
            loss = F.cross_entropy(model(*collate([rows[i] for i in ix])), y[ix])
            loss.backward()
            opt.step()
            total += loss.item() * len(ix)
        v = F.nll_loss(predict(model, va[0]), va[1]).item()
        log(f"lượt {ep:>2}: huấn luyện {total / len(rows):.4f}, kiểm định {v:.4f}")
        if v < best - 1e-4:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model.eval()


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--data", default="data/matches.jsonl")
    a.add_argument("--out", default="board.pt")
    a.add_argument("--width", type=int, default=128)
    a.add_argument("--lr", type=float, default=2e-3)
    a.add_argument("--decay", type=float, default=0.05)
    a.add_argument("--epochs", type=int, default=40)
    a.add_argument("--min-count", type=int, default=20)
    a.add_argument("--seed", type=int, default=0)
    o = a.parse_args()

    games = load(o.data)
    if len(games) < 100:
        raise SystemExit(f"Chỉ có {len(games)} trận, cần ít nhất 100 để chia tập.")
    parts = split(games)
    vocab = build_vocab(parts[0], o.min_count)
    tr, va, te = (tensors(p, vocab) for p in parts)
    print(f"{len(games)} trận (huấn luyện {len(parts[0])}, kiểm định {len(parts[1])}, kiểm tra {len(parts[2])}), {len(vocab)} đặc trưng")
    t = time.time()
    model = train(tr, va, len(vocab), o.width, o.lr, o.decay, epochs=o.epochs, seed=o.seed)
    print(f"Huấn luyện xong sau {time.time() - t:.0f} giây\n")

    y = te[1]
    print(f"{'Trên tập kiểm tra':<28}{'log loss':>9}{'sai số hạng':>12}{'đúng cặp':>14}{'lệch top 4':>15}")
    report("Đoán đều 8 hạng", torch.full((len(y), 8), 1 / 8).log(), y)
    base = fit_baseline(tr[2], tr[1])(te[2])
    report("Cấp + giá trị đội hình", base, y)
    net = predict(model, te[0])
    report("Mạng chấm đội hình", net, y)
    d, lo, hi = gain_interval(base, net, y)
    print(f"\nMạng giảm log loss {d:.4f} so với mốc cấp + giá trị (khoảng 95%: {lo:.4f} đến {hi:.4f}).")
    print("Mạng hơn mốc." if lo > 0 else "CHƯA chứng minh được mạng hơn mốc: thêm dữ liệu trước khi tăng cỡ mạng.")
    save(o.out, model, vocab, {"data": o.data, "games": len(games), "version": games[-1]["v"], "test_gain": d})
    print(f"Đã lưu {o.out}")


if __name__ == "__main__":
    main()
