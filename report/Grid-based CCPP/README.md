# Báo cáo OPTI — Chủ đề 6

Báo cáo LaTeX tiếng Việt dùng mẫu HCMUT, phông chữ Unicode và lớp tài liệu `report`. Mỗi chương bắt đầu ở trang mới. Tệp chính là [report.tex](report.tex). [Bản PDF tích hợp](report.pdf) gồm tám chương và ba phụ lục. Trước khi nộp, nhóm cần xác nhận tỷ lệ đóng góp, thời lượng video thực tế và phạm vi khai báo AI ở Phụ lục A.

## Phân công

| Chương | Nội dung | Phụ trách |
| --- | --- | --- |
| 1 | Mở đầu và tổng quan nghiên cứu liên quan | Long |
| 2 | Mô hình bài toán và độ phức tạp | Hiếu |
| 3 | Thuật toán và phân tích | Ánh (STC), Long (Wavefront và baseline), Cường (A* và BA*) |
| 4 | Thiết kế thực nghiệm | Hiếu phối hợp với Long (benchmark) và Ánh (thống kê) |
| 5 | Kết quả thực nghiệm và so sánh | Hiếu (E1, E6), Ánh (E2, E3, E4a), Long (E4b, E5), Cường (E4c và profiling BA*) |
| 6 | Mở rộng và cải tiến | Ánh và Cường |
| 7 | Kết luận và hạn chế | Hiếu |
| 8 | Tài liệu tham khảo | Cường |
| A–C | Phân công, tái lập và bảng E1 đầy đủ | Hiếu |

## Tạo lại bảng và biểu đồ E1

Bản LaTeX có sẵn hình và bảng trong `generated/`, có thể biên dịch độc lập.
Từ gốc repo, trong môi trường ảo đã cài `requirements.txt`, chạy các lệnh sau để sinh lại từ [CSV gốc](../../results/e1.csv).

```sh
python -m scripts.e1_tables
python -m scripts.e1_latex
```

Lệnh đầu tạo thống kê và năm biểu đồ trong `results/e1/`. Lệnh sau tạo bảng ví dụ, bảng Wilcoxon, biểu đồ hiệu theo cặp và hai bảng đầy đủ của Phụ lục C. Mỗi bảng giữ riêng từng cấu hình, kể cả `maze-64` có hệ số hạ mẫu 2. Kiểm định lấy hiệu Wavefront B trừ BA* và hiệu chỉnh Holm trên cả 10 cặp mỗi cấu hình và chỉ số.

Phần diễn giải dựa trên 30 quan sát hợp lệ mỗi nhóm. Nếu thiếu mẫu, lệnh tạo LaTeX dừng để tránh ghi sai cỡ mẫu. Khi thay bộ đo, đối chiếu lại nội dung, bảng và metadata trong [JSON gốc](../../results/e1.json). Xem [quy trình E1/E6](../../docs/e1_e6.md) và Phụ lục B để chạy lại. E6 dùng các đường đi của E1.

## Tái lập bảng cận dưới ở mục 2.3 (T31)

Từ thư mục gốc của dự án, chạy `python -m experiments.t31` trong môi trường đã cài `requirements.txt`.
[Cấu hình](../../configs/t31.yaml) dùng 30 seed riêng cho ví dụ trên lưới 64×64.
STC và BA* dùng cùng bản đồ và điểm xuất phát cho mỗi seed.

- `results/t31.csv` lưu từng lượt chạy. `N` đếm các ô tới được từ `start`, `U` đếm các ô phân biệt đã thăm. `lb` bằng `N - 1`.
- `gap_lb` chỉ tính khi phủ đủ và `N > 1`. `gap_visited` dùng cận `U - 1` khi `U > 1`. Các ô gap để trống khi đường không hợp lệ, lỗi hoặc timeout.
- `results/t31_summary.csv` ghi số mẫu `n`, trung vị và IQR theo từng bản đồ, thuật toán và metric. Nhân các tỷ lệ với 100 khi đưa vào bảng. Mẫu có `gap_lb` trống vẫn được tính cho `coverage` nếu đường hợp lệ.

Đây là ví dụ cho cận dưới. Phần E5 dùng solver để tìm độ dài tối ưu trên lưới nhỏ.

## Biên dịch

Chạy trong thư mục chứa `report.tex`. Với Tectonic, dùng `tectonic report.tex` cho toàn báo cáo hoặc `tectonic T25-T26.tex` cho riêng chương 2.

Với XeLaTeX và BibTeX, chạy lần lượt các lệnh sau để cập nhật trích dẫn và mục lục.

```sh
xelatex -interaction=nonstopmode -halt-on-error report.tex
bibtex report
xelatex -interaction=nonstopmode -halt-on-error report.tex
xelatex -interaction=nonstopmode -halt-on-error report.tex
```
