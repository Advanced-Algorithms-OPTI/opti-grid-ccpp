# T41 — Ablation E4c cho BA*

Chạy từ thư mục gốc:

```powershell
python experiments/e4c_bastar.py
```

## Thiết kế

Thí nghiệm dùng 30 instance nhỏ: 10 phòng (8–10 hàng, 12–21 cột), 10 răng
lược (9/11/13 hàng, 13–31 cột) và 10 xoắn ốc (9×9 đến 27×27). ID instance
duy nhất; mỗi instance có start cố định và seed cấu hình bằng 0. Baseline và
các biến thể dùng đúng cùng lưới/start. Baseline dùng thứ tự thẳng–trái–phải–
ngược, chọn frontier theo Euclid, heuristic Manhattan. Mỗi biến thể sau chỉ
đổi một yếu tố:

| Yếu tố | Baseline | Ablation |
| --- | --- | --- |
| Thứ tự chuyển động | Trái trước phải | Phải trước trái |
| Chọn backtracking point | Khoảng cách Euclid | Độ dài đường A* thực |
| Heuristic A* | Manhattan | 0 (Dijkstra) |

## Thống kê ghép cặp

Các dòng thí nghiệm được đưa vào pipeline T33 dưới dạng cặp baseline/ablation
cho từng instance và yếu tố. Dùng Wilcoxon signed-rank hai phía trên 30 cặp;
hiệu chỉnh Holm theo metric qua ba yếu tố, ngưỡng $\alpha=0.05$. Bảng mô tả
ghi median (IQR); runtime là giây.

| Yếu tố / mức | Độ dài | Quay 90° | Quay 180° | Overlap | Runtime | Gọi A* | Node mở rộng |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mặc định (đổi thứ tự) | 126 (72.75) | 18 (28.50) | 0 (8.75) | 0.06488 (0.8792) | 0.002791 (0.001997) | 2.5 (8.75) | 12 (58) |
| Phải trước trái | 123 (72.50) | 18 (22.75) | 0 (8.75) | 0.04881 (0.8792) | 0.002419 (0.001864) | 2 (8.75) | 11 (58) |
| Mặc định (chọn điểm) | 126 (72.75) | 18 (28.50) | 0 (8.75) | 0.06488 (0.8792) | 0.002791 (0.001997) | 2.5 (8.75) | 12 (58) |
| Chọn theo độ dài A* | 126 (72.75) | 18 (28.50) | 0 (8.75) | 0.06488 (0.8792) | 0.004222 (0.006072) | 25.5 (54.5) | 289.5 (1026.25) |
| Mặc định (heuristic) | 126 (72.75) | 18 (28.50) | 0 (8.75) | 0.06488 (0.8792) | 0.002791 (0.001997) | 2.5 (8.75) | 12 (58) |
| Heuristic bằng 0 | 126 (72.75) | 18 (28.50) | 0 (8.75) | 0.06488 (0.8792) | 0.002691 (0.001897) | 2.5 (8.75) | 38.5 (74.75) |

## Kết quả kiểm định

| Yếu tố | Metric | $p_{Holm}$ | Rank-biserial | Kết luận |
| --- | --- | ---: | ---: | --- |
| Thứ tự trái/phải | Độ dài | 1.000 | 0.429 | Không có ý nghĩa |
| Thứ tự trái/phải | Quay 90° | 1.000 | −0.167 | Không có ý nghĩa |
| Thứ tự trái/phải | Overlap | 1.000 | 0.429 | Không có ý nghĩa |
| Thứ tự trái/phải | Runtime | 0.0525 | +0.462 | Không có ý nghĩa |
| Chọn điểm A* | Độ dài | 1.000 | 0.000 | Không có ý nghĩa |
| Chọn điểm A* | Runtime | $1.54\times10^{-5}$ | −0.862 | Ablation chậm hơn |
| Chọn điểm A* | Số lần gọi A* | 0.000394 | −1.000 | Ablation gọi nhiều hơn |
| Chọn điểm A* | Node mở rộng | 0.000392 | −1.000 | Ablation mở rộng nhiều hơn |
| Heuristic | Độ dài | 1.000 | 0.000 | Không có ý nghĩa |
| Heuristic | Runtime | 0.700 | −0.084 | Không có ý nghĩa |
| Heuristic | Node mở rộng | 0.000392 | −1.000 | Heuristic 0 mở rộng nhiều hơn |

Coverage bằng 1 trên cả 30 instance và mọi biến thể. Đổi thứ tự trái/phải
không cho khác biệt có ý nghĩa sau hiệu chỉnh Holm. Chọn frontier theo độ dài
A* không đổi median độ dài, lượt quay hay overlap, nhưng làm tăng mạnh số lần
tìm kiếm và node mở rộng. Heuristic bằng 0 giữ median các metric đường đi
nhưng làm tăng node mở rộng. Đây là kết quả trên tập instance/kích thước đã
nêu, không suy rộng ra ngoài tập khảo sát.

Runtime được đo một lần cho mỗi instance–biến thể; vì vậy kết quả kiểm định
runtime có thể nhạy với nhiễu hệ thống và cần được diễn giải thận trọng.

## Kết quả có thể tái lập

- `results/e4c_bastar.csv`: 120 dòng thô (30 instance × 4 cấu hình).
- `results/e4c_bastar_paired.csv`: 180 dòng baseline/ablation ghép cặp cho T33.
- `results/e4c_bastar_tables/`: bảng median/IQR và Wilcoxon/Holm sinh bằng
  pipeline T33.
