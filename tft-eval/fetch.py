"""Tải trận xếp hạng rank cao từ Riot API, chỉ lưu đội hình và hạng.

Không lưu tên hay mã người chơi. Chạy lại sẽ tiếp tục từ chỗ dừng.
Key lấy từ biến môi trường RIOT_API_KEY, không ghi key vào file.
"""
import argparse
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from pathlib import Path

REGION = {"vn2": "sea", "sg2": "sea", "tw2": "sea", "oc1": "sea", "kr": "asia", "jp1": "asia",
          "na1": "americas", "br1": "americas", "la1": "americas", "la2": "americas",
          "euw1": "europe", "eun1": "europe", "tr1": "europe", "ru": "europe", "me1": "europe"}
COST = {0: 1, 1: 2, 2: 3, 4: 4, 6: 5}  # trường "rarity" của Riot -> giá tướng
RANKED = 1100


class Client:
    def __init__(self, key, limits=((20, 1), (100, 120)), opener=urllib.request.urlopen, sleep=time.sleep, clock=time.monotonic):
        self.key, self.limits, self.open, self.sleep, self.clock = key, limits, opener, sleep, clock
        self.sent = {}  # giới hạn tính riêng theo từng máy chủ

    def _wait(self, host):
        q = self.sent.setdefault(host, deque(maxlen=max(n for n, _ in self.limits)))
        for n, per in self.limits:
            if len(q) >= n:
                self.sleep(max(0, q[-n] + per * 1.02 - self.clock()))
        q.append(self.clock())

    def get(self, host, path, **query):
        url = f"https://{host}.api.riotgames.com{path}"
        if query:
            url += "?" + urllib.parse.urlencode(query)
        req = urllib.request.Request(url, headers={"X-Riot-Token": self.key, "User-Agent": "tft-eval"})
        for attempt in range(6):
            self._wait(host)
            try:
                with self.open(req, timeout=20) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                if e.code in (401, 403):
                    raise SystemExit(f"Riot từ chối key (HTTP {e.code}). Key phát triển hết hạn sau 24 giờ, hãy tạo lại.")
                if e.code == 404:
                    return None
                if e.code != 429 and e.code < 500:
                    raise
                self.sleep(float(e.headers.get("Retry-After") or 2 ** attempt))
            except (urllib.error.URLError, TimeoutError):
                self.sleep(2 ** attempt)
        raise SystemExit(f"Không gọi được {host} sau 6 lần thử.")


def parse(match, set_number):
    """Match của Riot -> một dòng dữ liệu, hoặc None nếu không phải trận cần lấy."""
    info = match["info"]
    ps = info["participants"]
    if info.get("queue_id") != RANKED or info.get("tft_set_number") != set_number:
        return None
    if sorted(p["placement"] for p in ps) != list(range(1, 9)):
        return None
    boards = [{
        "place": p["placement"],
        "level": p["level"],
        "traits": [[t["name"], t["tier_current"]] for t in p["traits"] if t["tier_current"] > 0],
        "units": [{"id": u["character_id"], "star": u["tier"], "cost": COST.get(u.get("rarity"), 5),
                   "items": u.get("itemNames") or []} for u in p["units"]],
    } for p in ps]
    if any(not b["units"] for b in boards):
        return None
    return {"id": match["metadata"]["match_id"], "t": info["game_datetime"], "v": info["game_version"],
            "set": set_number, "boards": boards}


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--platform", default="vn2", choices=sorted(REGION))
    a.add_argument("--set", type=int, default=19, dest="set_number")
    a.add_argument("--matches", type=int, default=5000, help="tổng số trận muốn có trong file")
    a.add_argument("--per-player", type=int, default=30)
    a.add_argument("--days", type=int, default=14, help="chỉ lấy trận trong số ngày gần đây")
    a.add_argument("--out", default="data/matches.jsonl")
    o = a.parse_args()
    # Trong phiên cloud, proxy tự gắn key thật nên giá trị giữ chỗ là đủ.
    api = Client(os.environ.get("RIOT_API_KEY", "placeholder"))
    out = Path(o.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen_path = out.with_suffix(".seen")
    seen = set(seen_path.read_text().split()) if seen_path.exists() else set()
    have = sum(1 for _ in out.open(encoding="utf-8")) if out.exists() else 0
    region, since = REGION[o.platform], int(time.time()) - o.days * 86400

    players = []
    for tier in ("challenger", "grandmaster", "master"):
        entries = (api.get(o.platform, f"/tft/league/v1/{tier}") or {}).get("entries", [])
        players += [e["puuid"] for e in sorted(entries, key=lambda e: -e["leaguePoints"]) if e.get("puuid")]
        print(f"{tier}: {len(entries)} người chơi", flush=True)
    if not players:
        raise SystemExit("Không lấy được người chơi nào. Kiểm tra máy chủ hoặc thử lại sau.")

    with out.open("a", encoding="utf-8") as f, seen_path.open("a") as sf:
        for puuid in players:
            ids = api.get(region, f"/tft/match/v1/matches/by-puuid/{puuid}/ids", count=o.per_player, startTime=since) or []
            for mid in ids:
                if have >= o.matches:
                    print(f"Đủ {have} trận trong {out}")
                    return
                if mid in seen:
                    continue
                m = api.get(region, f"/tft/match/v1/matches/{mid}")
                row = parse(m, o.set_number) if m else None
                if row:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    have += 1
                    if have % 100 == 0:
                        print(f"{have}/{o.matches} trận", flush=True)
                seen.add(mid)
                sf.write(mid + "\n")
                sf.flush()
    print(f"Hết người chơi, có {have} trận trong {out}")


if __name__ == "__main__":
    main()
