# T46 — A* phạt quay trong BA*

Chạy từ thư mục gốc bằng:

```powershell
python experiments/e4c_turn_astar.py
```

Script dùng cùng `configs/e4c_bastar.json` như E4c, cố định thứ tự chuyển động
và Euclid để chọn backtracking point, rồi chỉ thay λ. CSV đầu ra mặc định là
`results/e4c_turn_astar.csv`; mỗi dòng ghi instance/seed, λ, metric từ
`evaluate`, runtime, số lần gọi A*, số node mở rộng và trạng thái admissible.

Chi phí một bước là `1 + λ * turn`; `turn=1` khi hướng mới khác hướng trước
(quay 90° hoặc 180°), ngược lại bằng 0. Với bước đầu của một đoạn A*, hướng
trước được truyền từ đường BA* đã đi nếu có.

Heuristic Manhattan vẫn admissible (và consistent) cho mọi λ không âm: mỗi
bước có chi phí ít nhất 1, nên chi phí còn lại không thể nhỏ hơn khoảng cách
Manhattan. Vì vậy A* tối ưu theo **hàm mục tiêu có phạt quay**. Với λ>0, điều
này không khẳng định đường đi tối ưu theo độ dài đơn thuần; CSV không gắn nhãn
tối ưu độ dài.

Kết quả chạy hiện tại trên manifest nhỏ E4c cho thấy λ=0 khớp độ dài, turns,
overlap và số node với BA* mặc định trên ba instance. Test riêng so sánh λ=0
với `src/algos/astar.py` trên 24 cặp start–goal tương ứng các ca trong test
T21; tất cả cho cùng độ dài (kể cả cặp không có đường đi).
