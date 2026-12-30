import io
import json
import random
import sys
import urllib.error

import numpy as np
import pytest
import torch

import fake
import fetch
import predict as predict_cli
from common import build_vocab, encode, features, split
from model import BoardNet, collate, restore, save
from train import PLACES, fit_baseline, gain_interval, predict, tensors, train


@pytest.fixture(scope="module")
def games():
    return fake.make(2500, seed=1)


def fit(games):
    parts = split(games)
    vocab = build_vocab(parts[0], 20)
    tr, va, te = (tensors(p, vocab) for p in parts)
    model = train(tr, va, len(vocab), log=lambda *_: None)
    net = predict(model, te[0])
    return model, vocab, parts, net, gain_interval(fit_baseline(tr[2], tr[1])(te[2]), net, te[1])


@pytest.fixture(scope="module")
def fitted(games):
    return fit(games)


def test_features_ignore_result_fields(games):
    b = games[0]["boards"][0]
    assert features(b) == features({**b, "place": 99, "true": 99, "last_round": 99, "gold_left": 99})


def test_split_is_by_time_and_match(games):
    a, b, c = split(games)
    assert len(a) + len(b) + len(c) == len(games)
    assert max(g["t"] for g in a) < min(g["t"] for g in b) and max(g["t"] for g in b) < min(g["t"] for g in c)


def test_update_matches_full_recompute(games):
    b = json.loads(json.dumps(games[0]["boards"][0]))
    vocab = build_vocab(games[:200], 1)
    m = BoardNet(len(vocab))
    before = encode(b, vocab)
    b["units"][0]["star"] = 2 if b["units"][0]["star"] != 2 else 1
    after = encode(b, vocab)
    removed, added = list(before), []
    for f in after:
        removed.remove(f) if f in removed else added.append(f)
    assert added and len(added) < len(after)
    acc = m.update(m.accumulate(*collate([before])), added, removed)
    assert torch.allclose(acc, m.accumulate(*collate([after])), atol=1e-5)


def test_empty_board_in_batch():
    m = BoardNet(5)
    x = m(*collate([[0, 1], [], [2]]))
    assert torch.allclose(x[1], m(*collate([[]]))[0]) and torch.allclose(x[2], m(*collate([[2]]))[0])


def test_learns_true_strength(fitted):
    _, _, parts, net, (_, lo, _) = fitted
    true = np.array([b["true"] for g in parts[2] for b in g["boards"]])
    rank = lambda v: np.argsort(np.argsort(v))
    assert np.corrcoef(rank(-(net.exp() @ PLACES).numpy()), rank(true))[0, 1] > 0.85
    assert lo > 0


def test_no_gain_claimed_on_random_places(games):
    r = random.Random(0)
    shuffled = json.loads(json.dumps(games))
    for g in shuffled:
        for b, p in zip(g["boards"], r.sample(range(1, 9), 8)):
            b["place"] = p
    assert fit(shuffled)[4][1] <= 0


def test_save_restore_and_cli(fitted, games, tmp_path, monkeypatch, capsys):
    model, vocab, *_ = fitted
    save(tmp_path / "m.pt", model, vocab, {"games": 1, "version": "x"})
    m2, v2, _ = restore(tmp_path / "m.pt")
    rows = [encode(b, vocab) for b in games[0]["boards"]]
    assert v2 == vocab and torch.equal(predict(model, rows), predict(m2, rows))
    b = games[0]["boards"][0]
    b = {**b, "units": b["units"] + [{"id": "Unknown", "star": 1, "cost": 1, "items": []}]}
    (tmp_path / "b.json").write_text(json.dumps(b))
    monkeypatch.setattr(sys, "argv", ["predict.py", str(tmp_path / "b.json"), "--model", str(tmp_path / "m.pt")])
    predict_cli.main()
    assert "hạng trung bình" in (s := capsys.readouterr().out) and "chưa biết 2" in s


# --- Tải trận, dùng Riot API giả lập ---

RealClient = fetch.Client

def riot_match(mid, queue=1100, set_number=19):
    ps = [{"placement": k, "level": 8, "puuid": f"secret{k}", "riotIdGameName": "secret", "last_round": 30, "gold_left": 3,
           "traits": [{"name": "T", "tier_current": 1}, {"name": "Off", "tier_current": 0}],
           "units": [{"character_id": "DA_19_Ahri", "tier": 2, "rarity": 4, "itemNames": ["X"]}]} for k in range(1, 9)]
    return {"metadata": {"match_id": mid, "participants": ["secret"]},
            "info": {"queue_id": queue, "tft_set_number": set_number, "game_datetime": 1, "game_version": "v", "participants": ps}}


def http_error(code, **headers):
    return urllib.error.HTTPError("u", code, "", headers, None)


def client(replies, **kw):
    now = [0.0]
    slept = []

    def sleep(s):
        slept.append(s)
        now[0] += s

    def opener(req, timeout):
        r = replies.pop(0) if isinstance(replies, list) else replies(req)
        if isinstance(r, Exception):
            raise r
        return io.BytesIO(json.dumps(r).encode())

    return RealClient("k", opener=opener, sleep=sleep, clock=lambda: now[0], **kw), slept, now


def test_parse_keeps_no_player_identity():
    row = fetch.parse(riot_match("VN2_1"), 19)
    assert "secret" not in json.dumps(row) and row["boards"][0]["traits"] == [["T", 1]]
    assert row["boards"][0]["units"] == [{"id": "DA_19_Ahri", "star": 2, "cost": 4, "items": ["X"]}]
    assert fetch.parse(riot_match("a", queue=1090), 19) is None and fetch.parse(riot_match("a", set_number=18), 19) is None


def test_client_retries_and_stops_on_bad_key():
    c, slept, _ = client([http_error(429, **{"Retry-After": "7"}), http_error(503), {"ok": 1}])
    assert c.get("vn2", "/x") == {"ok": 1} and slept[0] == 7
    assert client([http_error(404)])[0].get("vn2", "/x") is None
    with pytest.raises(SystemExit, match="từ chối key"):
        client([http_error(403)])[0].get("vn2", "/x")


def test_rate_limit():
    c, _, now = client(lambda _: {})
    times = []
    for _ in range(250):
        c.get("sea", "/x")
        times.append(now[0])
    for n, per in c.limits:
        assert all(times[i + n] - times[i] >= per for i in range(len(times) - n))


def test_fetch_resumes_without_repeating(tmp_path, monkeypatch):
    asked = []

    def reply(req):
        path = req.full_url.split("riotgames.com")[1].split("?")[0]
        if "/league/" in path:
            assert "//vn2." in req.full_url
            return {"entries": [{"puuid": "p" + path[-3:], "leaguePoints": 1}]}
        assert "//sea." in req.full_url
        if path.endswith("/ids"):
            return [f"VN2_{i}" for i in range(6)]
        asked.append(path)
        i = int(path.split("_")[1])
        return riot_match(f"VN2_{i}", queue=1090 if i == 0 else 1100)

    monkeypatch.setattr(fetch, "Client", lambda key: client(reply)[0])
    out = tmp_path / "m.jsonl"
    for want in (3, 5):
        monkeypatch.setattr(sys, "argv", ["fetch.py", "--matches", str(want), "--out", str(out)])
        fetch.main()
        assert len(out.read_text().splitlines()) == want
    assert len(asked) == len(set(asked)) == 6
