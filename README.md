# OPTI — Grid-based CCPP

Bài tập lớn Advanced Algorithms, chủ đề 6: so sánh **STC**, **Wavefront** và **BA*** trên lưới, kèm hướng giảm số lần quay.

Nhóm OPTI: Hiếu (2670280), Long (2670323), Ánh (2670253), Cường (2670811).

Hợp đồng giao diện và metric nằm trong [`SPEC.md`](SPEC.md). Cả nhóm cần đồng ý bản đó trước khi viết thuật toán.

## Cài môi trường

Python 3.10 trở lên.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Kiểm tra khung

```bash
pytest
```

Kỳ vọng: các test layout, hợp đồng, map, evaluator và runner đều xanh.

## Chạy thử runner

```bash
python -m src.runner --config configs/smoke.yaml
```

Smoke M1 chạy STC, Wavefront B, BA*, Boustrophedon và Greedy nearest trên cùng lưới trống 8×8, seed 0. Kiểm tra 5 dòng `valid=true` trong `results/smoke.csv`. Một đường hợp lệ vẫn có thể bỏ sót ô.

## Chạy E1 và đối chiếu E6

Tải bốn bản đồ MovingAI theo [hướng dẫn T12](docs/benchmarks.md#tải-bản-đồ), rồi chạy từ gốc repo.

```bash
python -m experiments.benchmarks --check --build
python -m experiments.e1_main
python -m scripts.e1_tables
```

E1 ghi `results/e1.csv` và `results/e1.json`. Chạy riêng lệnh cuối để sinh lại [bảng median và IQR](results/e1/summary.md), bảng kiểm định và năm boxplot từ CSV. Xem [thiết lập, kết quả E1 và bảng đối chiếu E6](docs/e1_e6.md).

## Mốc đóng băng M3 (T52)

Tag [`v1.0-freeze`](https://github.com/Advanced-Algorithms-OPTI/opti-grid-ccpp/releases/tag/v1.0-freeze) trỏ tới commit `da5fe61` trên `master`. Mốc này bao gồm mã tối ưu cây khung T45, [kết quả giảm số lần quay](results/t45_turn_opt_reduction.md) và [dữ liệu E1](results/e1.csv) cùng [metadata đợt đo](results/e1.json). Sau mốc này chỉ sửa lỗi hoặc cập nhật README. Khi tái lập, ghi kết quả vào thư mục riêng để giữ nguyên số liệu tại mốc M3.

[`requirements-freeze.txt`](requirements-freeze.txt) ghi phiên bản của môi trường tham chiếu trên Python 3.13.2 và macOS arm64. Các phiên bản thư viện chính khớp metadata E1. Từ nhánh có tệp này, cài trong môi trường ảo bằng:

```bash
python -m pip install -r requirements.txt -c requirements-freeze.txt
python -m pytest -q
```

Cách cài ở phần **Cài môi trường** tiếp tục áp dụng cho Python 3.10 trở lên. Để đối chiếu thời gian chạy, xem thêm phần cứng và số tiến trình trong [ghi chú E1/E6](docs/e1_e6.md).

## Cấu trúc

| Đường dẫn | Nội dung | Phụ trách |
| --- | --- | --- |
| `SPEC.md`, `src/api.py` | Hợp đồng `plan(grid, start, seed)` và metric | Hiếu |
| `src/grid/`, `src/eval/`, `src/runner/` | Map, evaluator, runner | Hiếu |
| `src/algos/stc.py` | STC | Ánh |
| `src/algos/wavefront.py`, `baseline.py` | Wavefront và baseline | Long |
| `src/algos/astar.py`, `bastar.py` | A* và BA* | Cường |
| `src/exact/` | Solver cho optimality gap | Long |
| `src/stats/` | Wilcoxon, Holm, bảng | Ánh |
| `src/viz/` | Hình và animation | Cường |
| `src/ext/` | Mở rộng giảm số lần quay | Ánh, Cường |
| `experiments/`, `configs/`, `scripts/` | E1–E6, seed, sinh bảng | cả nhóm |
| `results/`, `report/` | CSV thô và LaTeX | cả nhóm |
| `docs/` | Biên bản họp và ghi chú paper | cả nhóm |

Lõi thuật toán tự viết. `networkx` chỉ để đối chiếu A* trong test. `ortools` chỉ cho solver chính xác.
