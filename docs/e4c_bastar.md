# T41 — Ablation E4c cho BA*

Chạy từ thư mục gốc dự án:

```powershell
python experiments/e4c_bastar.py
```

Kết quả CSV mặc định được ghi vào `results/e4c_bastar.csv`. Có thể thay tệp
cấu hình instance và đường dẫn đầu ra bằng `--config` và `--output`. Mỗi dòng
CSV có `variant`, `changed_factor`, `changed_setting` cùng toàn bộ tham số
đang dùng, nên xác định được chính xác yếu tố được đổi. Tất cả biến thể chạy
trên cùng instance và seed; `default` là paper / Euclid / Manhattan, các biến
thể còn lại mỗi lần chỉ đổi một yếu tố.

## Cấu hình đối chứng

| Biến thể | Thứ tự chuyển động | Chọn điểm backtracking | Heuristic A* | Yếu tố thay đổi |
| --- | --- | --- | --- | --- |
| `default` | Theo paper (thẳng, trái, phải, sau) | Euclid | Manhattan | Không — mốc đối chứng |
| `movement_order` | Thẳng, phải, trái, sau | Euclid | Manhattan | Thứ tự trái/phải |
| `backtracking_selection` | Theo paper | Độ dài đường A* thực | Manhattan | Cách chọn điểm |
| `astar_heuristic` | Theo paper | Euclid | 0 (Dijkstra) | Heuristic A* |

Khi chọn theo độ dài đường A*, chương trình tìm đường từ vị trí hiện tại tới
từng điểm trong frontier, chọn đường ngắn nhất và dùng lại đường đó để
backtracking. Vì vậy số lần gọi A* và số node mở rộng tăng, được tính đầy đủ
trong CSV.

## Kết quả lần chạy

Sinh bằng `python experiments/e4c_bastar.py --output results/e4c_bastar.csv`
ngày 17/12/2026. Số liệu dưới đây lấy trực tiếp từ CSV; độ dài là số bước,
các số lần A* và node mở rộng được cộng từ toàn bộ lần gọi của instance.

| Instance | Biến thể | Độ dài | Quay 90° | Quay 180° | Gọi A* | Node mở rộng |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Phòng 12×16 | Mặc định | 191 | 22 | 0 | 0 | 0 |
| Phòng 12×16 | Đổi thứ tự chuyển động | 191 | 22 | 0 | 0 | 0 |
| Phòng 12×16 | Đổi cách chọn điểm | 191 | 22 | 0 | 0 | 0 |
| Phòng 12×16 | Heuristic bằng 0 | 191 | 22 | 0 | 0 | 0 |
| Răng lược 9×13 | Mặc định | 67 | 11 | 6 | 6 | 37 |
| Răng lược 9×13 | Đổi thứ tự chuyển động | 67 | 11 | 6 | 6 | 37 |
| Răng lược 9×13 | Đổi cách chọn điểm | 67 | 11 | 6 | 21 | 187 |
| Răng lược 9×13 | Heuristic bằng 0 | 67 | 11 | 6 | 6 | 46 |
| Xoắn ốc 11×11 | Mặc định | 35 | 5 | 0 | 0 | 0 |
| Xoắn ốc 11×11 | Đổi thứ tự chuyển động | 35 | 5 | 0 | 0 | 0 |
| Xoắn ốc 11×11 | Đổi cách chọn điểm | 35 | 5 | 0 | 0 | 0 |
| Xoắn ốc 11×11 | Heuristic bằng 0 | 35 | 5 | 0 | 0 | 0 |

Cả 12 lần chạy đều hợp lệ và đạt coverage 1. Bộ instance hiện được khai báo
ở `configs/e4c_bastar.json`. Repo chưa có cấu hình hay dữ liệu T33 để xác nhận
đây là chính xác cùng bộ instance T33; dùng chung tệp cấu hình này cho T33
(hoặc thay nó bằng manifest T33) để đảm bảo so sánh cùng instance và seed.
