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

Lệnh đọc YAML, chạy planner giả (một bước, hoặc đứng yên nếu không có ô kề tự do) và ghi `results/smoke.csv`: một dòng cho mỗi lần chạy. Cùng file YAML thì cùng thứ tự algo × map × seed. Planner thật khai báo sau bằng `entry: module:function`.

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
