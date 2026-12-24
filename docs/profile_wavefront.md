# T36 — Profiling Wavefront

Tách thời gian BFS ban đầu khỏi thời gian thoát kẹt, đếm số lần kẹt `k`. Chính sách A và B tách riêng.

## Tái lập

```bash
python -m experiments.profile_wavefront --outputs 64 128 --repeats 5
```

Cần các file trong `data/mapf/` (xem `docs/benchmarks.md`). Lệnh in bảng
trung vị và ghi từng lần chạy vào `results/profile_wavefront.csv`.

Với mỗi bản đồ, script chọn trong **10 seed tuning** instance có thành phần liên thông của start lớn nhất,
để tập báo cáo không bị dùng. Chạy 5 lần cùng một instance rồi lấy trung vị. Máy: macOS, Python 3.13.

## Số đo (ngày 22/12/2026)

| family | output | policy | cells | k | field_ms | escape_ms | total_ms | length | coverage |
|---|---|---|---|---|---|---|---|---|---|
| room | 64 | A | 3232 | 1 | 4.2 | 0.0 | 4.2 | 24 | 0.008 |
| room | 64 | B | 3232 | 132 | 4.1 | 4.6 | 13.3 | 3936 | 1.000 |
| maze | 64 | A | 3309 | 1 | 4.7 | 0.0 | 4.9 | 167 | 0.051 |
| maze | 64 | B | 3309 | 58 | 4.6 | 3.5 | 12.8 | 3838 | 1.000 |
| maze | 128 | A | 14818 | 1 | 20.8 | 0.0 | 21.8 | 692 | 0.047 |
| maze | 128 | B | 14818 | 59 | 21.2 | 18.4 | 62.0 | 15901 | 1.000 |

`field_ms` là thời gian các lần BFS tạo trường nhãn (hai lần khi `goal=farthest`: một lần để tìm ô xa nhất,
một lần từ ô đó). `escape_ms` là tổng thời gian các lần BFS thoát kẹt. Phần `total_ms` còn lại là vòng đi
theo gradient.

## Đọc kết quả

- **Maze:** B kẹt 58 đến 59 lần. Ở cạnh 128, thoát kẹt tốn 18.4 ms, gần bằng BFS ban đầu (21.2 ms), và path
  dài 15 901 bước cho 14 818 ô (overlap khoảng 0.07).
- **Room (64):** B kẹt 132 lần, nhiều hơn maze, vì phòng nhỏ bị bỏ lại sau lưng khi đi qua cửa; path 3936 bước
  cho 3232 ô (overlap khoảng 0.22). Đây là chỗ chính sách B tốn kém, khác kết quả cũ trên bản đồ bị vỡ.
- **Chính sách A** có `k = 1` (lần kẹt làm nó dừng) và `escape_ms = 0`, chỉ phủ 0.8 đến 5% thành phần,
  nên thời gian của A không so sánh được với B về chi phí cho cùng kết quả.
- Mỗi dòng là một instance của họ bản đồ (chọn trong seed tuning), chưa phải trung bình trên tập báo cáo.
  Dùng bảng này để biết phần nào tốn thời gian, chưa dùng để kết luận về tốc độ giữa các thuật toán.
