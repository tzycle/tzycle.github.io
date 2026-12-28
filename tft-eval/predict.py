"""Chấm một hay nhiều đội hình bằng mạng đã huấn luyện.

File JSON là một đội hình hoặc danh sách đội hình, cùng dạng với phần "boards" của dữ liệu.
"""
import argparse
import json

from common import encode, features
from model import collate, restore
from train import PLACES, predict


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("boards")
    a.add_argument("--model", default="board.pt")
    o = a.parse_args()
    model, vocab, meta = restore(o.model)
    boards = json.load(open(o.boards, encoding="utf-8"))
    boards = boards if isinstance(boards, list) else [boards]
    p = predict(model, [encode(b, vocab) for b in boards]).exp()
    print(f"Mạng học từ {meta['games']} trận, phiên bản {meta['version']}")
    for k, (b, q) in enumerate(zip(boards, p), 1):
        print(f"\nĐội {k}: hạng trung bình {q @ PLACES:.2f}, top 4 {q[:4].sum() * 100:.0f}%, top 1 {q[0] * 100:.0f}%")
        print("  " + "  ".join(f"{i}:{v * 100:.0f}%" for i, v in enumerate(q, 1)))
        miss = [f for f in features(b) if f not in vocab]
        if miss:
            print(f"  Mạng chưa biết {len(miss)} đặc trưng, ví dụ: {', '.join(miss[:4])}")


if __name__ == "__main__":
    main()
