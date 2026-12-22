# OPTI — Grid-based coverage path planning

Dự án Python >= 3.10 so sánh STC, Wavefront và BA* trên cùng bộ bản đồ.
Đọc issue liên quan, SPEC.md, src/api.py và test của phần thay đổi.
SPEC.md đang chờ nhóm duyệt. Khi các nguồn mâu thuẫn, nêu điểm cần xác nhận
và tác động cụ thể. Đối chiếu biến thể thuật toán với mã giả của task.

## Commit messages

Viết tiêu đề và phần mô tả của commit bằng tiếng Anh.

## Code Review Rules

- Viết nhận xét bằng tiếng Việt, giữ nguyên tên hàm, cột CSV và thuật ngữ trong code.
- Chỉ báo lỗi do diff gây ra hoặc làm trầm trọng hơn. Bỏ qua góp ý thuần
  phong cách và phần việc thuộc issue khác chưa triển khai. Nếu PR mới phụ
  thuộc vào code chưa merge, nêu lỗi cụ thể khi chạy PR trên nhánh đích.

### Mức độ nghiêm trọng

Xếp lỗi theo tác động thực tế, từ cao xuống thấp. Ưu tiên sửa P0 và P1 trước khi merge.

| Mức | Tiêu chí |
| --- | --- |
| Critical (P0) | Gây mất dữ liệu không thể khôi phục hoặc làm sai toàn bộ kết quả thí nghiệm chính. |
| High (P1) | Âm thầm làm sai so sánh, chấp nhận path sai, mất khả năng tái lập, dừng cả batch trên đầu vào hợp lệ hoặc chặn toàn bộ test suite. |
| Medium (P2) | Lỗi có phạm vi giới hạn, chẳng hạn hiển thị sai độ phân tán hoặc số mẫu dù metric gốc vẫn đúng. |
| Low (P3) | Ảnh hưởng nhỏ nhưng xác định được trên một trường hợp cụ thể. |

### Nhận xét và đề xuất sửa

- Mỗi nhận xét tập trung vào một lỗi, mở đầu bằng mức độ và tiêu đề ngắn,
  ví dụ `[High · P1] Hai planner bị gộp vào cùng một đường fit`. Gắn nhận xét
  vào dòng hoặc đoạn thay đổi nhỏ nhất gây lỗi.
- Nêu đầu vào hoặc lệnh tái hiện, kết quả thực tế và mong đợi, nguyên nhân,
  tác động, cách sửa và test hồi quy với điều kiện kiểm tra cụ thể.
  Phân biệt kết quả đã chạy với nhận định từ việc đọc code.
- Dùng khối `suggestion` của GitHub khi đoạn thay thế áp dụng được trực tiếp
  vào các dòng đã chọn. Nếu cần sửa nhiều nơi, chỉ rõ từng vị trí, thứ tự
  và các bước phụ thuộc. Dùng code mẫu khi một thay đổi riêng lẻ chưa đủ.
- Mặc định báo cáo trong chat. Chỉ đăng hoặc sửa nhận xét trên GitHub khi
  người dùng yêu cầu, đúng phạm vi và mức độ được chọn. Khi review lại,
  kiểm tra commit mới nhất và các thảo luận hiện có. Nếu được yêu cầu cập nhật,
  sửa nhận xét của mình trong luồng cũ để tránh trùng lặp.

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

### CSV, thống kê và biểu đồ

- Kiểm tra tên planner, cấu hình bản đồ và khóa nhóm. Thử hai entry cùng
  tên hàm và hai mật độ vật cản cùng kích thước. Không gộp các nhóm khác
  nhau vào cùng median hoặc đường fit ngoài chủ đích của thí nghiệm.
- Đối chiếu `N` với kích thước lưới thực tế sau khi hạ độ phân giải.
  Với bản đồ từ file, `resolution` có thể là hệ số hạ độ phân giải.
  Kiểm tra slope bằng dữ liệu có quan hệ đã biết.
- Khi sinh lại báo cáo từ CSV, đối chiếu cấu hình thí nghiệm, seed, thông tin
  máy đo và phiên bản thư viện với bản gốc. Thử đổi máy tạo báo cáo.
  Metadata thiếu phải để trống hoặc ghi `unknown`, tránh lấy từ máy khác.
- Đối chiếu nhãn trục, legend và số mẫu với dữ liệu thực sự dùng cho từng
  metric, kể cả khi có timeout hoặc counter trống. Với thanh biểu diễn
  khoảng tứ phân vị, thử mẫu lệch `[1, 2, 3, 6, 7]`. Hai đầu phải là
  Q1 = 2 và Q3 = 6, median = 3 và IQR = 4.

## Kiểm chứng

Khi review, kiểm tra đúng commit của PR và các PR phụ thuộc. Chạy toàn bộ
test trên PR đang xét trước khi ghép thử với PR khác. Báo riêng từng kết quả.
Tái hiện lỗi và thử đề xuất sửa trong bản làm việc tạm khi có thể. Kiểm tra
test hồi quy thất bại trước khi sửa và thành công sau khi sửa.

Cài phụ thuộc bằng `python -m pip install -r requirements.txt` trong môi trường ảo.
Chạy `python -m pytest -q` từ thư mục gốc. Với thay đổi runner, kiểm tra thêm
`python -m src.runner --config configs/smoke.yaml` trong bản làm việc tạm
để tránh ghi đè kết quả. Đối chiếu CSV với cấu hình và báo rõ bước chưa chạy.
