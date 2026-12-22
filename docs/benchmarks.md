# T12 — Benchmark và tập instance

`configs/benchmarks.yaml` chốt bản đồ, cạnh lưới và seed cho E1, E4, E5. Bộ nạp là `experiments/benchmarks.py`.

## Tập instance

Instance là `(họ, cạnh lưới đầu ra, seed)`. Mỗi cấu hình có **10 seed tuning** (1001 đến 1010) và **30 seed
báo cáo** (2001 đến 2030), hai tập rời nhau, ghi tường minh trong YAML. Có 14 cấu hình, nên 140 instance tuning
và 420 instance báo cáo. Cả bộ có 3 cạnh khác nhau (32, 64, 128), đúng yêu cầu E1 của sheet kế hoạch.

| Họ | Cạnh 32 | Cạnh 64 | Cạnh 128 | Nguồn |
|---|---|---|---|---|
| `room` | `room-32-32-4` | `room-64-64-8` | không có | MovingAI MAPF, kích thước gốc |
| `maze` | `maze-32-32-2` | `maze-128-128-10` hạ f=2 | `maze-128-128-10` | MovingAI MAPF |
| `random10/20/30` | sinh | sinh | sinh | `src.grid.random_obstacles`, mật độ 0.1, 0.2, 0.3 |

Với `room` và `maze`, bản đồ cố định; seed chỉ đổi ô start và phần ngẫu nhiên của planner. Với `random*`,
mỗi seed là một bản đồ riêng nên YAML chỉ lưu seed.

## Tải bản đồ

Thư mục `data/` nằm trong `.gitignore` (file của bên thứ ba). Tải gói MAPF của MovingAI rồi giải nén đúng
các file cần dùng vào thư mục riêng:

```bash
mkdir -p data/_dl data/mapf
curl -sSL -o data/_dl/mapf-map.zip https://movingai.com/benchmarks/mapf/mapf-map.zip
unzip -o data/_dl/mapf-map.zip room-32-32-4.map room-64-64-8.map maze-32-32-2.map maze-128-128-10.map -d data/mapf
rm -r data/_dl
```

## Kiểm tra

```bash
python -m experiments.benchmarks --check          # đếm instance, seed trùng, file thiếu
python -m experiments.benchmarks --check --build  # dựng thêm một instance cho mỗi cấu hình
```

Kỳ vọng: 30 instance báo cáo cho mỗi cấu hình, `seeds shared between tuning and report: 0`, thoát mã 0.
`pytest tests/test_benchmarks.py` kiểm các luật này (seed không trùng, đủ 30 seed báo cáo, ít nhất 3 cạnh).

Dùng cho runner: `Benchmarks.runner_maps()` trả danh sách `maps:` đúng định dạng `src.runner`, và
`seeds` của một tập là danh sách `seeds:` của cùng file.

## Cạnh đầu ra và hệ số hạ độ phân giải

Mỗi họ file khai báo các `levels`: `{output, path, factor}`. `factor = 1` dùng bản đồ đúng kích thước gốc.
`factor > 1` hạ độ phân giải theo SPEC mục 5 (ô ra tự do khi mọi ô nguồn trong khối `f×f` đều tự do). Với
bản đồ `random` runner ghi `resolution = 1` và cạnh nằm ở `height`/`width`, nên cột `resolution` trong CSV
**không** cùng nghĩa giữa họ file và họ random; phân biệt bằng cột `family`.

CSV của runner không có cột cạnh lưới, nên `runner_maps()` ghi cạnh vào tên họ (`maze-32`, `random20-64`). Nếu không,
hai cạnh khác nhau của cùng họ trùng khóa `(family, resolution, seed)` và pipeline thống kê (PR 35) từ chối ghép cặp.

## Vì sao dùng bản đồ MAPF kích thước gốc

Bản đồ 512×512 (`64room_000`, `maze512-16-0`) không dùng được: ở hệ số 32 trở lên chúng gần như rỗng, và ở
`f = 2` đến 8 cửa phòng rộng 1 ô bị xóa nên mỗi instance room chỉ còn **một phòng** (xem số đo cũ trong lịch sử
nhóm). Bản đồ MAPF nhỏ giữ nguyên cửa. Đã đo: tất cả file trong bảng trên ở kích thước gốc đều có **1 thành phần
liên thông**; `maze-128-128-10` ở `f = 2` vẫn 1 thành phần (3309 ô), còn `room-32-32-4` ở `f = 2` vỡ thành
64 ô rời nên không hạ.

## Điểm cần nhóm xác nhận

1. **SPEC mục 5 viết hệ số `f` là 32, 64, 128, 256.** Sheet kế hoạch (HD Thực nghiệm) lại nói N là cạnh
   lưới 32, 64, 128 và scaling 32² đến 256². YAML theo cạnh đầu ra. Cần Hiếu xác nhận và sửa câu trong SPEC.
2. **Không có room 128×128** trong MAPF của MovingAI, nên `room` chỉ có hai cạnh (32, 64). Điều này vẫn
   đạt «ít nhất 3 cạnh» ở cấp cả bộ, nhưng so sánh theo cạnh của room chỉ có hai điểm. Nếu nhóm cần ba điểm
   cho room thì phải tự sinh bản đồ room hoặc chấp nhận hạ độ phân giải làm vỡ cửa.
3. **Cạnh 256 (E2 scaling)** chưa nằm trong bộ này; chạy riêng bằng `random*` với `outputs: [256]`.
4. Tập tuning và báo cáo dùng **cùng file bản đồ** và chỉ khác seed. Nếu muốn tách chặt hơn, tuning dùng file
   MAPF khác (`room-64-64-16`, `maze-32-32-4`, `maze-128-128-2` đều đã tải); chưa làm vì issue chỉ yêu cầu hai
   tập seed rời nhau.
