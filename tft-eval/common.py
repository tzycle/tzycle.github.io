"""Đọc dữ liệu trận, chia tập và biến một đội hình thành danh sách đặc trưng."""
import json
from collections import Counter

# Mỗi dòng của file .jsonl là một trận:
# {"id", "t": thời điểm (ms), "v": phiên bản, "set": mùa,
#  "boards": [{"place": 1..8, "level", "traits": [[tên, bậc], ...],
#              "units": [{"id", "star", "cost", "items": [...]}, ...]}, ...]}


def load(path):
    with open(path, encoding="utf-8") as f:
        games = [json.loads(line) for line in f if line.strip()]
    games = list({g["id"]: g for g in games}.values())  # bỏ trận trùng
    return sorted(games, key=lambda g: (g["t"], g["id"]))


def split(games, valid=0.1, test=0.1):
    """Chia theo thời gian và theo trận: 8 đội hình cùng trận luôn ở cùng một tập."""
    n = len(games)
    a, b = int(n * (1 - valid - test)), int(n * (1 - test))
    return games[:a], games[a:b], games[b:]


def features(board):
    """Đặc trưng thưa. Không dùng vòng bị loại, vàng còn lại, thời gian sống
    hay sát thương gây ra: các số đó gần như nói thẳng ra hạng."""
    out = [f"level:{board['level']}"]
    for u in board["units"]:
        out += [f"unit:{u['id']}", f"unit:{u['id']}*{u['star']}"]
        for item in u["items"]:
            out += [f"item:{item}", f"pair:{u['id']}+{item}"]
    out += [f"trait:{name}@{tier}" for name, tier in board["traits"] if tier > 0]
    return out


def build_vocab(games, min_count):
    """Chỉ giữ đặc trưng xuất hiện đủ nhiều, để mạng không học thuộc ca hiếm."""
    c = Counter(f for g in games for b in g["boards"] for f in set(features(b)))
    return {f: i for i, f in enumerate(sorted(f for f, n in c.items() if n >= min_count))}


def encode(board, vocab):
    return [vocab[f] for f in features(board) if f in vocab]


def simple_stats(board):
    """Đặc trưng của mốc so sánh: cấp, giá trị đội hình, số trang bị."""
    value = sum(u["cost"] * 3 ** (u["star"] - 1) for u in board["units"])
    return [board["level"], value, sum(len(u["items"]) for u in board["units"])]
