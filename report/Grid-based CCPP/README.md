# Mẫu báo cáo OPTI — Chủ đề 6

Báo cáo LaTeX tiếng Việt dùng mẫu HCMUT, phông chữ Unicode và lớp tài liệu `report`. Mỗi chương bắt đầu ở trang mới. Tệp chính là [report.tex](report.tex). [Bản PDF xem trước](report.pdf) còn các mục chờ thành viên hoàn thiện.

## Phân công

| Chương | Nội dung | Phụ trách |
| --- | --- | --- |
| 1 | Mở đầu và tổng quan nghiên cứu liên quan | Long |
| 2 | Mô hình bài toán và độ phức tạp | Hiếu |
| 3 | Thuật toán và phân tích | Ánh (STC), Long (Wavefront và baseline), Cường (A* và BA*) |
| 4 | Thiết kế thực nghiệm | Hiếu phối hợp với Long (benchmark) và Ánh (thống kê) |
| 5 | Kết quả thực nghiệm và so sánh | Hiếu (E1, E6), Ánh (E2, E3, E4a), Long (E4b, E5), Cường (E4c và profiling BA*) |
| 6 | Mở rộng và cải tiến | Ánh, Cường nếu thực hiện |
| 7 | Kết luận và hạn chế | Hiếu |
| 8 | Tài liệu tham khảo | Cường |

## Cách dùng

1. Kiểm tra thông tin giảng viên, ngày nộp và thành viên trong `report.tex`.
2. Viết phần được giao trong `sections/`. Thống nhất với nhóm trước khi đổi thứ tự ghép chương trong tệp chính.
3. Thay các ghi chú và phần giữ chỗ bằng nội dung, chứng minh và số liệu thực tế trước khi nộp. Độ dài gợi ý cho toàn báo cáo là 15–25 trang.
4. Đặt hình trong `graphics/`, thêm chú thích, nhãn và nguồn. Ghi tài liệu tham khảo vào `ccpp.bib`.

## Biên dịch

Chạy trong thư mục chứa `report.tex`. Với Tectonic, dùng `tectonic report.tex` cho toàn báo cáo hoặc `tectonic T25-T26.tex` cho riêng chương 2.

Với XeLaTeX và BibTeX, chạy lần lượt các lệnh sau để cập nhật trích dẫn và mục lục.

```sh
xelatex -interaction=nonstopmode -halt-on-error report.tex
bibtex report
xelatex -interaction=nonstopmode -halt-on-error report.tex
xelatex -interaction=nonstopmode -halt-on-error report.tex
```
