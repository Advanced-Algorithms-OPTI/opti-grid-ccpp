# Đo thời gian các pha BA*

Chạy từ thư mục gốc dự án bằng lệnh `python scripts/profile_bastar.py`. Script
kiểm tra đường đi có hợp lệ và phủ hết bản đồ trước khi in bảng. Tỷ lệ phần
trăm là thời gian thực hiện ba pha: chọn và thực hiện bước quét, tìm kiếm A*
và cập nhật frontier/danh sách backtracking; các tỷ lệ được chuẩn hóa theo tổng thời gian
của ba pha này. Pha cập nhật frontier tính cả thao tác thêm/xóa phần tử khi
cập nhật vùng lân cận và khi xử lý điểm tới hạn/stale target. Không tính thời
gian khởi tạo, dựng lưới ô đã thăm và chọn đích frontier; vì vậy đây không
phải phân rã toàn bộ runtime.
Planner thường `plan()` không đọc đồng hồ profiling; chỉ `plan_with_stats()`
bật đo thời gian, tránh cộng chi phí instrumentation vào runtime benchmark
thông thường. Script truyền bản sao lưới vào planner và giữ lưới gốc cho
evaluator.
Số node A* mở rộng là tổng số node hợp lệ lấy khỏi hàng đợi ưu tiên (bao gồm
đích nếu tìm thấy), cộng qua tất cả các lần gọi.

<!-- PROFILE_TABLE_START -->
| Bản đồ | Ô trống | Số lần gọi A* | Node A* mở rộng | Quét | A* | Cập nhật frontier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Phòng 20x30 | 600 | 0 | 0 | 13.3% | 0.0% | 86.7% |
| Răng lược 21x31 | 166 | 15 | 170 | 17.7% | 27.0% | 55.3% |

Sinh bởi `python scripts/profile_bastar.py` ngày 22/12/2026 (thời gian phụ
thuộc môi trường chạy; chạy lại lệnh để cập nhật số liệu).
<!-- PROFILE_TABLE_END -->
