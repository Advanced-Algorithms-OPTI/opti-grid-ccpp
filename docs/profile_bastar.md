# Đo thời gian các pha BA*

Chạy từ thư mục gốc dự án bằng lệnh `python scripts/profile_bastar.py`. Script
kiểm tra đường đi có hợp lệ và phủ hết bản đồ trước khi in bảng. Tỷ lệ phần
trăm là thời gian thực hiện ba pha: chọn bước quét, tìm kiếm A* và cập nhật
frontier/danh sách backtracking; các tỷ lệ được chuẩn hóa theo tổng thời gian
của ba pha này. Chúng không tính thời gian khởi tạo, dựng lưới ô đã thăm và
chọn đích frontier, nên không đại diện cho tỷ lệ trên toàn bộ thời gian chạy.
Số node A* mở rộng là tổng số node hợp lệ lấy khỏi hàng đợi ưu tiên (bao gồm
đích nếu tìm thấy), cộng qua tất cả các lần gọi.

<!-- PROFILE_TABLE_START -->
| Bản đồ | Ô trống | Số lần gọi A* | Node A* mở rộng | Quét | A* | Cập nhật frontier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Phòng 20x30 | 600 | 0 | 0 | 11.8% | 0.0% | 88.2% |
| Răng lược 21x31 | 166 | 15 | 170 | 17.1% | 29.3% | 53.5% |

Sinh bởi `python scripts/profile_bastar.py` ngày 17/12/2026 (thời gian phụ
thuộc môi trường chạy; chạy lại lệnh để cập nhật số liệu).
<!-- PROFILE_TABLE_END -->
