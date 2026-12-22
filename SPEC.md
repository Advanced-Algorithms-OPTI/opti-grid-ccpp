# SPEC — hợp đồng giao diện và metric

Chủ đề 6, nhóm OPTI. Bản này chốt các quyết định dùng chung trước khi viết STC, Wavefront và BA*. Nguồn: sheet kế hoạch, mục «Quy ước chung» và các điểm cần xác nhận trước khi code.

Trạng thái: **chờ cả nhóm đồng ý**. Chưa phải bản đã review.

## 1. Lưới

- `grid` là `numpy.ndarray` bool, 2 chiều, shape `(H, W)`.
- `True` = ô tự do. `False` = vật cản hoặc ô ngoài vùng xét.
- Chỉ số 0-based. Hàng tăng xuống dưới, cột tăng sang phải.
- Robot chiếm đúng **một** ô. Không có bán kính, không có ô chéo.

## 2. Chuyển động

Bốn hướng, mỗi bước dài 1:

| Tên | `(dr, dc)` |
| --- | --- |
| Bắc | `(-1, 0)` |
| Đông | `(0, +1)` |
| Nam | `(+1, 0)` |
| Tây | `(0, -1)` |

Hai ô kề nhau khi chúng khác đúng một tọa độ và hiệu tọa độ đó có trị tuyệt đối bằng 1. Không đứng yên, không nhảy, không đi chéo. Paper gốc dùng 8 hướng vẫn chuẩn hóa về 4 hướng; khác biệt đó ghi ở E6.

## 3. Ô thô STC

- Ô thô là khối **2×2**, gốc cố định tại `(0, 0)`.
- Ô thô `(i, j)` gồm các ô nhỏ `(2i, 2j)`, `(2i, 2j+1)`, `(2i+1, 2j)`, `(2i+1, 2j+1)`.
- Ô thô tự do chỉ khi cả bốn ô nhỏ nằm trong bản đồ và đều tự do.
- Hàng hoặc cột lẻ dư ra không thuộc ô thô nào. STC được phép bỏ các ô đó. Đó là ô bị sót, không phải lỗi evaluator.

## 4. Chữ ký hàm

```python
def plan(grid, start, seed) -> list[tuple[int, int]]:
    ...
```

- `start` là `(row, column)`. `grid[start]` phải là `True`.
- `seed` là `int`. Cùng `(grid, start, seed)` thì cùng một path. Mọi chỗ ngẫu nhiên nhận seed này. Không gọi `random` toàn cục không seed.
- Path là `list[(r, c)]`, **gồm ô start**. `path[0] == start`. Path rỗng là không hợp lệ.
- Hai phần tử liên tiếp phải kề 4 hướng và cả hai phải là ô tự do.
- Thuật toán không tự báo metric. Mọi số liệu chính thức do evaluator tính.

Kiểu tương ứng nằm ở `src/api.py` (`Planner`).

## 5. Hạ độ phân giải và start

Hạ độ phân giải theo hệ số `f` (32, 64, 128, 256 khi thí nghiệm dùng các mức đó):

- Ô ra `(i, j)` tự do khi **mọi** ô nguồn trong `[i*f, (i+1)*f) × [j*f, (j+1)*f)` đều tự do.
- Không dùng luật đa số.
- Hàng hoặc cột nguồn không đủ một khối bị bỏ.

Start của một lần chạy:

1. Nếu còn ít nhất một ô tự do thuộc ô thô 2×2 tự do, chọn đều trong số các ô đó bằng `seed`.
2. Nếu không, chọn đều trong mọi ô tự do bằng `seed`.
3. Thành phần liên thông là các ô tự do tới được từ start bằng bước 4 hướng. Mẫu số coverage là kích thước thành phần này, kể cả start.
4. Mọi thuật toán trong cùng một run nhận cùng `grid`, cùng `start`, cùng `seed`.
5. Log ghi `start_in_free_coarse` (bool).

`plan` luôn bắt đầu tại `start` đã cho. Nếu start không nằm trong ô thô tự do, STC được đi trên ô tự do tới một ô thô tự do rồi mới phủ; đoạn đi tới đó tính vào length và overlap.

## 6. Path của STC

STC xuất **path mở**: mỗi sub-cell được phủ xuất hiện đúng một lần, không thêm start vào cuối để khép vòng. Trên phần được phủ, overlap phải bằng 0. Độ dài (số bước) bằng số ô được phủ trừ 1.

## 7. Metric

`evaluate(grid, start, path)` trả về:

| Khóa | Nghĩa |
| --- | --- |
| `valid` | `path[0] == start`, mọi bước kề 4 hướng, không đụng `False` |
| `coverage` | (số ô tự do khác nhau trên path và thuộc thành phần của start) / (số ô tự do của thành phần đó) |
| `length` | số bước = `len(path) - 1` |
| `turns90` | số lần đổi sang hướng vuông góc |
| `turns180` | số lần đảo chiều |
| `overlap` | `(len(path) - số ô khác nhau trên path) / số ô khác nhau trên path` |

Quy tắc quay, giữa hai bước liên tiếp `d_i` và `d_{i+1}`:

- cùng hướng: không tính quay
- tích vô hướng bằng 0: một lần quay 90°
- tích vô hướng bằng −1: một lần quay 180°, không tách thành hai lần 90°
- bước đầu tiên không có hướng trước, nên không tính quay

`valid == False` thì các metric kia không dùng để so sánh. Coverage và overlap chỉ có nghĩa khi path hợp lệ và có ít nhất một ô.

Ví dụ overlap: path không lặp ô nào thì overlap = 0. Path 5 ô trong đó một ô bị vào lại thì `len(path) = 5`, số ô khác nhau = 4, overlap = 1/4.

## 8. Ngoài metric chính

Runner được ghi thêm, không thay các khóa trên: thời gian chạy, số ô hoặc node đã duyệt, số lần backtrack, số lần gọi A*, bộ nhớ đỉnh, seed, phiên bản thư viện, cấu hình máy. Seed của từng instance nằm trong `configs/`.

Ba số đếm do planner ghi vào `SearchCounters` (`src/api.py`): `nodes`, `backtracks`, `astar_calls`. Runner tạo một đối tượng và truyền vào `plan(..., counters=...)` khi hàm có tham số `counters`. Trường để `None`, hoặc planner không nhận `counters`, thì ô CSV để trống — không ghi 0. Thời gian chỉ bọc `plan`, không bọc `evaluate`. Quá timeout thì dòng đó ghi `timeout` và để trống metric; các lần chạy còn lại vẫn tiếp tục.

## 9. Việc chưa chốt ở đây

Luật riêng của từng thuật toán (biến thể Wavefront, bảng ưu tiên BA*, chiến lược cây STC) thuộc mã giả của người phụ trách và phải đối chiếu paper. SPEC này chỉ khóa phần dùng chung để so sánh còn công bằng.
