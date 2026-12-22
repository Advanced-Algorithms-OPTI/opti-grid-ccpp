# OPTI — Grid-based coverage path planning

Dự án Python >= 3.10 so sánh STC, Wavefront và BA* trên cùng bộ bản đồ.
Đọc issue liên quan, SPEC.md, src/api.py và test của phần thay đổi.
SPEC.md đang chờ nhóm duyệt. Khi các nguồn mâu thuẫn, nêu điểm cần xác nhận
và tác động cụ thể. Đối chiếu biến thể thuật toán với mã giả của task.

## Code Review Rules

- Viết nhận xét bằng tiếng Việt, giữ nguyên tên hàm, cột CSV và thuật ngữ trong code.
- Chỉ báo lỗi do diff gây ra hoặc làm trầm trọng hơn. Gắn từng lỗi vào dòng
  thay đổi nhỏ nhất có liên quan. Nêu đầu vào tái hiện, kết quả thực tế,
  kết quả mong đợi và cách kiểm thử hồi quy. Bỏ qua góp ý thuần phong cách.
- Ưu tiên P1 khi thay đổi âm thầm làm sai kết quả so sánh, chấp nhận đường đi
  sai, gây mất khả năng tái lập hoặc khiến cả batch dừng trên đầu vào hợp lệ.
  Không coi phần việc thuộc issue khác chưa triển khai là lỗi của PR.

### Lưới và planner

- Lưới bool 2D dùng (row, col) từ 0, True là ô tự do. Kiểm tra biên âm
  trước khi truy cập NumPy. Khi hạ độ phân giải, chỉ giữ khối đủ kích thước
  và toàn ô tự do. Bỏ phần dư ở mép dưới và phải.
- Chọn đều theo seed trong các ô nhỏ thuộc khối 2×2 tự do căn từ (0, 0).
  Nếu không có khối phù hợp, chọn trong mọi ô tự do. Kiểm tra cả lưới trống.
- plan(grid, start, seed) phải tái lập được, trả list bắt đầu tại start.
  Tọa độ nguyên, mỗi bước có khoảng cách Manhattan bằng 1, luôn trên ô tự do.
  Kiểm tra đường nối khi backtrack và trường hợp chỉ có một ô tới được.
- STC xuất đường mở, không lặp ô trong phần phủ. Mép lẻ có thể bị bỏ sót
  và vẫn tính vào mẫu số nếu tới được. Tính cả đoạn đi từ start tới khối đầu.

### Evaluator và thí nghiệm

- Chấm độc lập bằng src/eval trên bản đồ ban đầu. Thử planner sửa grid tại chỗ
  và path chứa tọa độ phân số. Không để ép kiểu biến bước sai thành bước hợp lệ.
- Coverage dùng số ô riêng biệt đã thăm trong thành phần liên thông 4 hướng
  của start chia cho kích thước thành phần đó. Length bằng len(path) - 1
  với path hợp lệ. Overlap bằng số lượt thăm dư chia cho số ô riêng biệt.
  A → B → A có length 2, overlap 0.5, một turns180 và không có turns90.
- Dùng cùng grid, start và seed cho các planner trong một instance. Chỉ đo
  thời gian plan. Giữ thứ tự và đủ dòng CSV theo cấu hình. Counter chưa đo
  để trống, giá trị đo được bằng 0 phải giữ. Timeout để trống metric.
  Lỗi hoặc timeout của một lần chạy phải cho phép các lần sau tiếp tục.
- Khi ghép cặp thống kê, đối chiếu đúng instance và seed. Loại kết quả
  không hợp lệ khỏi so sánh metric, báo số lần lỗi và timeout riêng.

## Kiểm chứng

Cài phụ thuộc bằng `python -m pip install -r requirements.txt` trong môi trường ảo.
Chạy `python -m pytest -q` từ thư mục gốc. Với thay đổi runner, kiểm tra thêm
`python -m src.runner --config configs/smoke.yaml` trong bản làm việc tạm
để tránh ghi đè kết quả. Đối chiếu CSV với cấu hình và báo rõ bước chưa chạy.
