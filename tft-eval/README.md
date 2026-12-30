# Mạng chấm đội hình TFT

Nhập một đội hình (tướng, sao, trang bị, tộc hệ, cấp), mạng trả về xác suất về từng hạng 1 đến 8.
Kiến trúc kiểu NNUE: cộng vector của các đặc trưng thưa, rồi đưa qua ba lớp nhỏ.

## Cách chạy

```bash
pip install -r requirements.txt

# Thử bằng dữ liệu GIẢ, không cần key
python fake.py
python train.py --data data/fake.jsonl --out data/fake.pt

# Dữ liệu thật
export RIOT_API_KEY=...        # không ghi key vào file hay commit
python fetch.py --platform vn2 --matches 5000
python train.py
python predict.py doi_hinh.json
```

Với giới hạn của key phát triển (100 lượt gọi mỗi 2 phút), tải được tối đa khoảng 50 trận mỗi phút,
tức 5.000 trận mất khoảng 1 giờ 40 phút. Chạy lại `fetch.py` sẽ tiếp tục từ chỗ dừng.

`doi_hinh.json` là một đội hình hoặc danh sách đội hình:

```json
{"level": 8, "traits": [["TEN_TOC_HE", 2]],
 "units": [{"id": "DA_19_Ahri", "star": 2, "cost": 4, "items": ["DA_AdaptiveHelm"]}]}
```

## Đọc kết quả huấn luyện

`train.py` so mạng với mốc chỉ dùng cấp, giá trị đội hình và số trang bị, trên các trận mới nhất
mà mạng chưa thấy. Chỉ nên tin mạng khi nó báo "Mạng hơn mốc".

## Giới hạn

- **Đội hình cuối trận.** Riot API chỉ có đội hình lúc người chơi bị loại hoặc trận kết thúc.
  Người hạng 8 bị loại sớm nên đội hình yếu hơn, người hạng 1 chơi lâu nên đội hình mạnh hơn.
  Vì vậy mạng chấm đội hình giữa trận sẽ bị lệch về hạng thấp. Chưa dùng để quyết định roll hay lên cấp.
- **Tương quan, không phải nhân quả.** Tướng hay xuất hiện ở đội thắng chưa chắc làm đội đó thắng.
- **Không biết đối thủ, máu, vàng hay vị trí đứng.**
- **Theo phiên bản.** Khi có bản cập nhật cân bằng, cần tải trận mới và huấn luyện lại.
- `last_round`, `gold_left`, thời gian sống và sát thương không được đưa vào mạng vì chúng tiết lộ hạng.

Dữ liệu tải về không chứa tên hay mã người chơi. Thư mục `data/` và file `.pt` không được commit.

## Các file

| File | Việc |
|---|---|
| `fetch.py` | Tải trận từ Riot API |
| `fake.py` | Tạo trận giả để thử code |
| `common.py` | Chia tập, tạo đặc trưng |
| `model.py` | Mạng và cập nhật gia tăng |
| `train.py` | Huấn luyện, so với mốc |
| `predict.py` | Chấm đội hình |
| `test_tft_eval.py` | Kiểm thử: `python -m pytest` |
