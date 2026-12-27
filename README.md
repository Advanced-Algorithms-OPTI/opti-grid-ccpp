# OPTI — Grid-based Coverage Path Planning

Bài tập lớn môn Advanced Algorithms, chủ đề 6. Dự án tự cài đặt **STC**, **Wavefront** và **BA\*** để tìm đường phủ kín bản đồ lưới, so sánh với hai mốc đối chứng (Boustrophedon, Greedy nearest), và mở rộng theo hướng giảm số lần quay.

- Báo cáo: [report.pdf](report/Grid-based%20CCPP/report.pdf)
- Video: [Xem trên Google Drive](https://drive.google.com/file/d/15Mmr7g2PpamL_QJtEdTt7KrLWGooKnw8/view?usp=sharing)
- Kết quả so sánh chính: [bảng trung vị và IQR](results/e1/summary.md), [phần diễn giải](docs/e1_e6.md)

![Ba thuật toán chạy trên cùng một bản đồ](results/algorithm_comparison/stc_wavefront_bastar.gif)

## Cài đặt

Cần Python 3.10 trở lên. Chạy mọi lệnh từ thư mục gốc của repo.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Kiểm tra nhanh

```bash
python -m pytest -q
python -m src.runner --config configs/smoke.yaml
```

Lệnh sau chạy năm thuật toán trên lưới 8×8 và ghi `results/smoke.csv`, gồm 5 dòng `valid=true`.

## Dùng thử trên bản đồ tự vẽ

Lưu đoạn mã sau thành `thu.py` ở thư mục gốc của repo rồi chạy `python thu.py`. Trong `rows`, dấu `.` là ô trống và `#` là vật cản. `(0, 0)` là ô xuất phát, viết theo `(hàng, cột)` và đếm từ 0 ở góc trên bên trái.

```python
import numpy as np
from src.algos import bastar, stc, wavefront
from src.eval import evaluate

rows = ["........",
        "..##....",
        "..##....",
        "......#.",
        "........",
        "........"]
grid = np.array([[c == "." for c in row] for row in rows])

for planner in (stc, wavefront, bastar):
    path = planner.plan(grid.copy(), (0, 0), seed=0)
    print(planner.__name__, evaluate(grid, (0, 0), path))
```

Mỗi dòng in ra là kết quả của một thuật toán: `coverage` là độ phủ (1.0 là phủ hết), `length` là số bước, `turns90` và `turns180` là số lần rẽ và quay đầu, `overlap` là tỉ lệ đi lặp.

Để thử bản đồ khác, sửa `rows` và ô xuất phát `(0, 0)` ở cả hai chỗ trong vòng lặp. Các hàng phải dài bằng nhau và ô xuất phát phải là ô trống.

Để xem đường đi dưới dạng GIF và hình trên bản đồ dựng sẵn:

```bash
python scripts/demo_bastar.py                  # results/bastar_demo/
python scripts/demo_algorithm_comparison.py    # ghi đè results/algorithm_comparison/
```

## Chạy lại kết quả

**1. Tải bản đồ MovingAI** (không nằm trong repo):

```bash
mkdir -p data/_dl data/mapf
curl -sSL -o data/_dl/mapf-map.zip https://movingai.com/benchmarks/mapf/mapf-map.zip
unzip -o data/_dl/mapf-map.zip room-32-32-4.map room-64-64-8.map maze-32-32-2.map maze-128-128-10.map -d data/mapf
rm -r data/_dl
python -m experiments.benchmarks --check --build
```

**2. Chạy thí nghiệm.** Đầu ra nằm trong `results/rerun/` để không ghi đè số liệu gốc. Tổng thời gian khoảng 10–15 phút trên Apple M1 Pro. `{2001..2030}` là cú pháp của bash và zsh.

```bash
# Mục 5.1: so sánh chính, 5 thuật toán × 14 cấu hình × 30 seed
python -m experiments.e1_main --jobs 6 --output results/rerun/e1/e1.csv
python -m scripts.e1_tables --input results/rerun/e1/e1.csv --output-dir results/rerun/e1

# Mục 5.2: thời gian chạy theo kích thước lưới
python -m experiments.e2_scaling --algos stc bastar --output-dir results/rerun/e2

# Mục 5.3: độ phủ bị mất của STC
python -m experiments.e3_stc_loss --output-dir results/rerun/e3

# Mục 5.4–5.6: các biến thể của STC, Wavefront và BA*
python -m experiments.e4a_tree --seeds {2001..2030} --output-dir results/rerun/e4a
python -m experiments.e4b_wavefront --output results/rerun/e4b/wavefront.csv \
    --tests-output results/rerun/e4b/tests.csv --variants-output results/rerun/e4b/variants.csv
python -m experiments.e4c_bastar --output results/rerun/e4c/bastar.csv

# Mục 5.8: khoảng cách tới độ dài tối ưu
python -m experiments.e5_gap --output results/rerun/e5/gap.csv

# Chương 6: tối ưu cây khung và A* phạt quay
python -m experiments.e4a_turn_opt --seeds {2001..2030} --output-dir results/rerun/turn_opt
python -m experiments.e4c_turn_astar --output results/rerun/e4c/turn_astar.csv

# Mục 2.3: ví dụ cho cận dưới, ghi results/t31.csv và results/t31_summary.csv
python -m experiments.t31
```

Seed cố định nên độ phủ, độ dài, số lần quay và tỉ lệ đi lặp phải trùng với báo cáo. Thời gian chạy khác theo máy. Máy đo và phiên bản thư viện của lần so sánh chính nằm trong [e1.json](results/e1.json).

**3. Sinh lại bảng và biểu đồ của so sánh chính từ số liệu gốc**, không cần chạy lại thuật toán:

```bash
python -m scripts.e1_tables
python -m scripts.e1_latex
```

Cách biên dịch báo cáo nằm trong [README của báo cáo](report/Grid-based%20CCPP/README.md).

## Cấu trúc

| Đường dẫn | Nội dung |
| --- | --- |
| [SPEC.md](SPEC.md), `src/api.py` | Giao diện `plan(grid, start, seed)` và định nghĩa chỉ số |
| `src/algos/` | STC, Wavefront, BA\*, A\* và hai mốc đối chứng |
| `src/ext/` | Mở rộng giảm số lần quay |
| `src/exact/` | Lời giải tối ưu trên lưới nhỏ |
| `src/grid/`, `src/eval/`, `src/runner/` | Bản đồ, bộ đánh giá, bộ chạy thí nghiệm |
| `src/stats/`, `src/viz/` | Thống kê, hình và animation |
| `configs/`, `experiments/`, `scripts/` | Cấu hình, thí nghiệm, sinh bảng và biểu đồ |
| `tests/` | Unit test |
| `results/`, `report/`, `docs/` | Số liệu, báo cáo, ghi chú |

## Thành viên

| Thành viên | MSSV | Phụ trách mã nguồn |
| --- | --- | --- |
| Dương Minh Hiếu | 2670280 | Lưới, bộ đánh giá, runner, so sánh chính, cận dưới |
| Đỗ Nguyễn Hưng Long | 2670323 | Benchmark, Wavefront, hai mốc đối chứng, lời giải tối ưu |
| Đỗ Ngọc Ánh | 2670253 | STC, thống kê, tối ưu cây khung |
| Lưu Chí Cường | 2670811 | A\*, BA\*, A\* phạt quay, trực quan hóa |

## Nguồn

Nhóm tự viết lõi thuật toán dựa trên mô tả trong các bài báo:

- **STC:** Gabriely và Rimon, 2001.
- **Wavefront:** Zelinsky và cộng sự, ICAR 1993.
- **BA\*:** Viet và cộng sự, 2013, [doi:10.1007/s10489-012-0406-4](https://doi.org/10.1007/s10489-012-0406-4).
- **A\*:** Hart, Nilsson và Raphael, 1968, [doi:10.1109/TSSC.1968.300136](https://doi.org/10.1109/TSSC.1968.300136).
- **Giảm số lần quay:** Lu và cộng sự, TMSTC\*, 2023, [arXiv:2212.02231](https://arxiv.org/abs/2212.02231). Repo không sao chép [mã của tác giả](https://github.com/CourierLo/TMSTC-Star).
- **Bản đồ phòng và mê cung:** [MovingAI MAPF benchmarks](https://movingai.com/benchmarks/mapf/index.html).

OR-Tools chỉ dùng để tìm lời giải tối ưu. NetworkX chỉ dùng trong test để đối chiếu A\*. Phạm vi sử dụng AI được khai báo ở Phụ lục A của báo cáo.
