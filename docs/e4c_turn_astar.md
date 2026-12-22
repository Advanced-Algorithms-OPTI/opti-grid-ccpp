# T46 — A* phạt quay trong BA*

Chạy từ thư mục gốc:

```powershell
python experiments/e4c_turn_astar.py
```

Thí nghiệm dùng cùng 30 instance nhỏ của E4c, cố định thứ tự chuyển động và
tiêu chí Euclid, chỉ thay $\lambda\in\{0,0.25,0.5,1,2\}$. CSV ghi metric từ
evaluator, runtime, số lần gọi A*, số node mở rộng và trạng thái admissible.
Mỗi lượt được ghi ngay sau khi chạy; nếu planner lỗi hoặc coverage chưa đủ,
cột `error` lưu nguyên nhân, metric chưa đo để trống và batch tiếp tục với
các mức $\lambda$ còn lại. Mỗi planner nhận bản sao lưới riêng; evaluator luôn
chấm trên lưới đầu vào ban đầu.

Với path $P=(v_0,\ldots,v_L)$, hướng bước $d_i=v_i-v_{i-1}$ và
$\tau_i=\mathbb{I}[d_i\ne d_{i-1}]$ cho $i>1$ (còn $\tau_1=0$), hàm mục tiêu là
\[
J_\lambda(P)=\sum_{i=1}^L(1+\lambda\tau_i)
=L+\lambda(T_{90}+T_{180}).
\]
Đổi hướng 90° và 180° đều nhận cùng một khoản phạt. Khi bắt đầu một đoạn
backtracking, hướng ngay trước đoạn đó được dùng nếu đã có.

Manhattan vẫn admissible và consistent với mọi $\lambda\geq0$, vì mỗi bước
có chi phí ít nhất 1. A* vì thế tối ưu theo hàm mục tiêu $J_\lambda$; với
$\lambda>0$, không khẳng định tối ưu theo độ dài thuần.

## Kết quả mô tả

Median (IQR) trên 30 instance cho từng giá trị $\lambda$:

| $\lambda$ | Độ dài | Quay 90° | Quay 180° | Overlap | Runtime (s) | Gọi A* | Node mở rộng |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 126 (72.75) | 18 (28.50) | 0 (8.75) | 0.06488 (0.8792) | 0.001065 (0.000784) | 2.5 (8.75) | 12 (58) |
| 0.25 | 126 (72.75) | 18 (28.50) | 0 (8.75) | 0.06488 (0.8792) | 0.001260 (0.000677) | 2.5 (8.75) | 12 (58) |
| 0.5 | 126 (72.75) | 18 (28.50) | 0 (8.75) | 0.06488 (0.8792) | 0.001171 (0.000875) | 2.5 (8.75) | 12 (58) |
| 1 | 126 (72.75) | 18 (28.50) | 0 (8.75) | 0.06488 (0.8792) | 0.001153 (0.000799) | 2.5 (8.75) | 12 (58) |
| 2 | 126 (72.75) | 18 (28.50) | 0 (8.75) | 0.06488 (0.8792) | 0.001212 (0.000898) | 2.5 (8.75) | 13 (58) |

Coverage bằng 1 cho cả 150 lượt chạy. Trên tập này, tăng $\lambda$ chưa làm
thay đổi median độ dài, lượt quay hoặc overlap; số node mở rộng chỉ tăng nhẹ
ở median khi $\lambda=2$. Do đó chưa quan sát được lợi ích giảm lượt quay
trong tập instance hiện tại. Runtime chỉ đo một lần trên mỗi instance–$\lambda$,
nên các thay đổi nhỏ về runtime cần được diễn giải thận trọng.

Với $\lambda=0$, đường có cùng độ dài như A* Manhattan trên 24 cặp
start--goal dùng để kiểm tra T21, bao gồm các cặp không có đường đi.
