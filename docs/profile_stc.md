# T35 — Profiling STC

Phụ trách: Ánh. Review: Hiếu.

## Lệnh chạy lại

Chạy từ thư mục gốc của repo (dùng `cProfile` có sẵn trong thư viện chuẩn Python, không cần cài thêm gói ngoài `requirements.txt`):

```bash
python scripts/profile_stc.py --side 256 --tree dfs --seeds 0 1 2 3 4
```

Lệnh trên chạy `src.algos.stc.plan` trên cỡ bản đồ lớn nhất của thí nghiệm E2 (`e2_open`, lưới mở `256×256`, `N = 65,536` ô nhỏ, `16,384` ô thô `2×2`), chiến lược cây mặc định `tree="dfs"`, lặp qua đúng 5 seed của E2 (`0, 1, 2, 3, 4`). `sample_start` được tính trước khi bật `cProfile` để chỉ đo `plan`.

## Kết quả tách 3 phần

Đo trên Python 3.11.4, NumPy 2.2.2, Windows 10 (Intel64, 8 luồng), tổng 5 lần chạy (`plan` cumtime = `1.5265s`, trung bình `0.3053s / lần`):

| Hạng | Phần | Hàm trong `src/algos/stc.py` | Cumtime 5 lần (s) | Trung bình / lần (s) | Tỉ lệ theo `plan` |
| --- | --- | --- | ---: | ---: | ---: |
| 1 | Dựng chu trình sub-cell | `_build_subcell_graph` | 0.6575 | 0.1315 | 43.1% |
| 2 | Dựng cây khung | `_build_spanning_tree` | 0.5606 | 0.1121 | 36.7% |
| 3 | Duyệt path | `_trace_open_cycle` | 0.1857 | 0.0371 | 12.2% |
| – | Khác (`assert`, `downsample`, ...) | phần còn lại trong `plan` | 0.1228 | 0.0246 | 8.0% |

Thứ hạng 3 phần: **`_build_subcell_graph` > `_build_spanning_tree` > `_trace_open_cycle`**.

Trích bảng `cProfile` (`sort_stats("cumtime")`, lọc `src/algos/stc.py`):

```text
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        5    0.002    0.000    1.527    0.305 src/algos/stc.py:20(plan)
        5    0.612    0.122    0.657    0.131 src/algos/stc.py:232(_build_subcell_graph)
        5    0.000    0.000    0.561    0.112 src/algos/stc.py:128(_build_spanning_tree)
        5    0.409    0.082    0.561    0.112 src/algos/stc.py:175(_fill_dfs_tree)
        5    0.165    0.033    0.186    0.037 src/algos/stc.py:272(_trace_open_cycle)
    81915    0.107    0.000    0.132    0.000 src/algos/stc.py:138(add_edge)
   327685    0.074    0.000    0.092    0.000 src/algos/stc.py:71(<genexpr>)
        5    0.000    0.000    0.000    0.000 src/algos/stc.py:301(_pick_clockwise_neighbor)
```

## Kết luận

Trên bản đồ mở `256×256` của E2 (`tree="dfs"`), phần **dựng chu trình sub-cell (`_build_subcell_graph`)** chiếm nhiều thời gian nhất với **43.1%** tổng thời gian `plan` (`0.1315s / 0.3053s` mỗi lần chạy), theo sau là dựng cây khung (`_build_spanning_tree`, `36.7%`) và duyệt path (`_trace_open_cycle`, `12.2%`).

## Ghi chú ngắn

- `_build_subcell_graph` tốn nhiều thời gian nhất vì phải cấp phát `dict` gồm `4m = 65,536` đỉnh sub-cell (mỗi đỉnh một `list` kề) và thực hiện `8m = 131,072` lượt `append` tuple tọa độ bằng Python thuần trên mỗi lần chạy.
- Riêng dòng `assert all(len(nbrs) == 2 for nbrs in adj.values())` ở `src/algos/stc.py:71` tốn `0.092s / 5` lần (~6.0% `plan`), chiếm phần lớn mục "Khác".
- Với `tree="bfs"` và `tree="dfs_straight"`, thứ hạng 3 phần không đổi (`_build_subcell_graph` > `_build_spanning_tree` > `_trace_open_cycle`). Riêng `tree="prim_random"` thì `_build_spanning_tree` vượt lên đứng đầu (~51%) do gọi `rng.integers` và cập nhật danh sách `frontier` ở mỗi cạnh ô thô.
