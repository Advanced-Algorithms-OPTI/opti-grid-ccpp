# Demo so sánh STC, Wavefront và BA*

Tạo một GIF riêng cho từng thuật toán, một GIF tổng hợp xếp ba animation
cạnh nhau, đồ thị coverage tích lũy theo số bước và hình tô các ô tự do STC
không phủ:

```powershell
python scripts/demo_algorithm_comparison.py
```

Đầu ra gồm `stc.gif`, `wavefront.gif`, `baastar.gif` và
`stc_wavefront_bastar.gif`, cùng hai hình PNG, được ghi vào
`results/algorithm_comparison/`. Cả ba planner nhận bản
sao của cùng bản đồ 8×10, cùng `start=(0, 0)` và `seed=0`. Vật cản làm một số
khối thô 2×2 không hợp lệ; STC chỉ phủ các khối hoàn toàn tự do nên còn ô tự
do tới được nhưng không được phủ. Hai planner còn lại được chấm trên cùng
lưới bằng `src.eval.evaluate`.

GIF dùng cùng một thang tiến trình: mỗi khung tăng tối đa một bước cho mỗi
planner; đường nào kết thúc sớm giữ nguyên ở panel của mình. Đồ thị dùng số ô
duy nhất đã thăm chia cho thành phần liên thông chứa start, đúng định nghĩa
coverage của evaluator.
