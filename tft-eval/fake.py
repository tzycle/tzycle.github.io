"""Tạo trận GIẢ để thử code. Không phản ánh sức mạnh thật của bất kỳ tướng nào.

Sức mạnh thật của từng đội hình (trường "true") được biết trước, nên có thể kiểm tra
mạng có học ra hay không. Code huấn luyện không đọc trường này.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def make(n_games, seed=0):
    r = np.random.default_rng(seed)
    n_units, n_traits, n_items = 60, 12, 20
    cost = np.sort(r.integers(1, 6, n_units))
    power = 0.35 * cost + r.normal(0, 0.35, n_units)
    item_power = r.normal(0.25, 0.12, n_items)
    synergy = r.normal(0, 0.3, (n_units, n_items))  # tướng hợp hay không hợp trang bị
    trait_of = np.array([r.choice(n_traits, 2, replace=False) for _ in range(n_units)])
    trait_power = np.abs(r.normal(0.6, 0.35, n_traits))
    games = []
    for g in range(n_games):
        boards, strength = [], []
        for _ in range(8):
            level = int(r.choice([7, 8, 9, 10], p=[0.2, 0.45, 0.28, 0.07]))
            main = r.integers(n_traits)
            w = np.where((trait_of == main).any(1), 5.0, 1.0) * np.exp(-0.5 * (cost - (level - 5)) ** 2 / 2.5)
            ids = r.choice(n_units, level, replace=False, p=w / w.sum())
            s, units = 0.0, []
            for k, u in enumerate(ids):
                p3 = 0.25 if cost[u] <= 3 else 0.02
                star = int(r.choice([1, 2, 3], p=[0.35, 0.65 - p3, p3]))
                items = [int(i) for i in r.integers(0, n_items, 3)] if k < 3 else []
                s += power[u] * (1, 1.6, 2.6)[star - 1] + sum(item_power[i] + synergy[u, i] for i in items)
                units.append({"id": f"FAKE_Unit{u:02d}", "star": star, "cost": int(cost[u]), "items": [f"FAKE_Item{i:02d}" for i in items]})
            traits = []
            for t in range(n_traits):
                n = int((trait_of[ids] == t).any(1).sum())
                tier = (n >= 2) + (n >= 4) + (n >= 6)
                s += trait_power[t] * tier
                if tier:
                    traits.append([f"FAKE_Trait{t:02d}", int(tier)])
            boards.append({"level": level, "traits": traits, "units": units, "true": round(float(s), 4)})
            strength.append(s)
        order = np.argsort(-(np.array(strength) + r.gumbel(0, 1.0, 8)))
        for place, i in enumerate(order, 1):
            boards[i]["place"] = place
        games.append({"id": f"FAKE_{seed}_{g}", "t": g, "v": "fake", "set": 0, "boards": boards})
    return games


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--games", type=int, default=6000)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", default="data/fake.jsonl")
    o = a.parse_args()
    Path(o.out).parent.mkdir(parents=True, exist_ok=True)
    with open(o.out, "w", encoding="utf-8") as f:
        for g in make(o.games, o.seed):
            f.write(json.dumps(g) + "\n")
    print(f"Đã ghi {o.games} trận giả vào {o.out}")
