# T20 — Quy ước BA* và đối chiếu Viet et al. (2013)

Nguồn đối chiếu: H. H. Viet, V. H. Dang, M. N. U. Laskar và T. Chung,
“BA*: an online complete coverage algorithm for cleaning robots”, *Applied
Intelligence* 39(2), 217–235, 2013, DOI
[10.1007/s10489-012-0406-4](https://doi.org/10.1007/s10489-012-0406-4).

## Các điểm giữ lại

- Robot thực hiện một chuyển động boustrophedon cho tới khi gặp **điểm tới
  hạn**.
- Tại điểm tới hạn, các ô đã thăm còn kề ô chưa thăm được giữ trong danh sách
  backtracking.
- Điểm backtracking tiếp theo được chọn bằng một tiêu chí tham lam dựa trên
  khoảng cách tới điểm tới hạn; bản cài đặt này mặc định dùng khoảng cách
  Euclid.
- A* nối điểm tới hạn với điểm backtracking trên vùng đã biết/đã thăm, tránh
  vật cản, rồi tiếp tục boustrophedon.
- Thuật toán dừng khi danh sách backtracking rỗng.

## Khác biệt bắt buộc bởi SPEC của repo

- Paper mô tả robot online với tiling và có các điều kiện ứng viên dựa trên
  lân cận 8 hướng. Repo này chốt lưới ô vuông, bước đi 4 hướng
  `(-1, 0), (0, 1), (1, 0), (0, -1)`, nên BA* dùng **4 hướng ở mọi nơi**:
  boustrophedon, frontier và A*.
- Paper có A* trên tiling và bước làm trơn A*SPT. Bản này dùng A* 4 hướng tự
  viết trên các ô đã thăm, không làm trơn, vì path của repo chỉ cho phép bước
  4 hướng và không đi chéo.
- Vì API của repo là offline `plan(grid, start, seed)`, toàn bộ bản đồ được
  cung cấp ngay từ đầu. `seed` được nhận để giữ đúng chữ ký planner nhưng
  thuật toán BA* không cần ngẫu nhiên.

## Quy ước cài đặt

- Boustrophedon ưu tiên đi thẳng theo hướng hiện tại; khi bị chặn, ưu tiên ô
  ngang theo thứ tự trái rồi phải, sau đó mới xét ô phía sau để không bỏ sót
  ô kề chưa thăm. Sau bước ngang, hướng quét đảo chiều.
- Điểm tới hạn chỉ được xác định khi **không còn bất kỳ láng giềng 4 hướng
  nào là ô tự do chưa thăm**; chỉ bị chặn phía trước chưa đủ để kết luận.
- Frontier dùng `set` để thêm/xóa O(1) và một danh sách thứ tự chèn có lazy
  deletion. Khi chọn, dùng khóa `(khoảng cách Euclid, thứ tự chèn)`; vì vậy
  hòa được giải theo thứ tự thêm vào.
- Bộ đếm `backtracks` là số lần nối thành công tới một frontier bằng A*;
  `astar_calls` là số lần gọi A*. Hàm `plan` trả path và nhận thêm
  từ khóa tùy chọn `counters` để runner ghi hai số đếm, kể cả khi bằng 0.
  `plan_with_stats` còn đo thời gian từng pha để dùng riêng cho profiling.
