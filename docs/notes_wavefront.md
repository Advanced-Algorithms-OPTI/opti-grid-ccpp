# T16 — Quy ước Wavefront

Trạng thái: **bản nháp của Long, chờ Hiếu và nhóm xác nhận.** Chưa đối chiếu từng dòng
với `docs/paper/2212.02231v1.pdf`; nguồn thuật toán là Zelinsky, Jarvis, Byrne và
Yuta (1993), «Planning paths of complete coverage of an unstructured environment by a
mobile robot», ICAR. Điểm nào paper repo khác thì sửa ở đây trước khi sửa code.

## Biến thể được chốt

- **Trường khoảng cách.** Một lần BFS 4 hướng từ `goal`, kiểu `int32`. Ô vật cản và ô
  không tới được giữ −1. Không cập nhật lại trường trong lúc đi.
- **Vòng phủ.** Đánh dấu ô hiện tại đã thăm. Trong các láng giềng 4 hướng chưa thăm, chọn
  ô có nhãn tốt nhất theo `direction`.
  - `high` (mặc định): chọn nhãn **cao nhất**, tức đi ra xa `goal` trước, `goal` được
    phủ sau cùng. Đây là cách đọc của Zelinsky: `goal` ở cuối đường.
  - `low`: chọn nhãn thấp nhất, tức tiến dần về `goal`. Có để làm ablation.
- **Goal.** `farthest` (mặc định): ô tự do xa `start` nhất theo BFS; nếu nhiều ô bằng nhau
  thì lấy ô đầu tiên theo thứ tự hàng rồi cột. `start`: lấy chính ô start.
  Giữ cả hai để E4b so sánh, vì issue T40 yêu cầu so goal.
- **Tie-break khi nhiều láng giềng cùng nhãn.**
  - `fixed`: thứ tự Bắc, Đông, Nam, Tây.
  - `keep_heading`: ưu tiên ô nằm theo hướng bước trước; nếu không có thì dùng `fixed`.
  - `random`: chọn đều theo `seed` bằng `numpy.random.default_rng(seed)`.
- **Thoát kẹt.** Kẹt là khi không còn láng giềng chưa thăm trong khi thành phần liên thông
  của start vẫn còn ô chưa thăm.
  - Chính sách `A`: dừng. Coverage có thể dưới 100%.
  - Chính sách `B` (mặc định): BFS 4 hướng tới ô chưa thăm gần nhất rồi đi tiếp. Quãng
    đường này nằm trong path, nên tính vào length và overlap.
- **Cầu chì.** Không quá `10 * N` bước, `N` là số ô tự do của thành phần chứa start. Hết
  cầu chì thì dừng và vẫn trả path.
- **Đếm.** `k` là số lần kẹt. Runner chưa có cột `k`, nên `plan` gán `k` vào
  `SearchCounters.backtracks`, và số ô lấy khỏi hàng đợi BFS vào `SearchCounters.nodes`.
  `astar_calls` để trống.

## Khác biệt bắt buộc bởi SPEC của repo

- Paper gốc dùng 8 hướng; repo chỉ dùng 4 hướng, nên cả BFS lẫn chọn láng giềng đều 4
  hướng. Nhãn vì vậy là khoảng cách Manhattan trên đường đi, không phải khoảng cách chéo.
- Zelinsky mô phỏng robot trong bản đồ biết trước, nên khớp với `plan(grid, start, seed)`
  offline. Không có cảm biến, không có bản đồ chưa biết.
- Paper không có chính sách thoát kẹt B. Đó là phần thêm của nhóm; với chính sách A, kết
  quả gần nhất với bản gốc.

## Điểm cần nhóm xác nhận

1. Mặc định `high` + `farthest` có đúng với mã giả trong paper repo không?
2. `k` ghi qua `backtracks` có ổn không, hay Hiếu thêm cột `stuck` riêng cho runner?
3. Cầu chì `10 * N` dùng `N` của thành phần start, không phải của cả lưới.
