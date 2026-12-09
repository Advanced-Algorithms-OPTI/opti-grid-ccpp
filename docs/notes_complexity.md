# Ghi chú T07 — độ khó phủ và ý tưởng giảm số lần quay

Người đọc: Hiếu. Review: Ánh. Phục vụ mục độ khó trong báo cáo và phần mở rộng T45.

Đã đọc bản PDF của Arkin, Fekete và Mitchell (2000) và bản arXiv của Lu, Zeng, Tang và Lam (TMSTC*). Ghi chú này chỉ giữ ý cần dùng. Không chứng minh lại đầy đủ, và không lấy mã TMSTC* vào repo.

## 1. Lawn mowing và milling

Nguồn: Esther M. Arkin, Sándor P. Fekete, Joseph S. B. Mitchell. Approximation algorithms for lawn mowing and milling. *Computational Geometry: Theory and Applications* 17(1–2):25–50, 2000. DOI `10.1016/S0925-7721(00)00015-8`. Bản thảo trước đó tên “The lawnmower problem”, CCCG 1993.

Cho miền phẳng \(R\) và một dao cắt \(\chi\) (họ xét hình tròn bán kính 1 hoặc hình vuông cạnh 1, tâm là điểm quy chiếu). Một tour phủ \(R\) nếu mọi điểm của \(R\) nằm trong ít nhất một vị trí của \(\chi\) dọc tour.

- **Lawn mowing:** \(\chi\) được đi ra ngoài \(R\). Ứng với phun sơn, soi quang, tìm kiếm.
- **Milling:** \(\chi\) không được chạm điểm ngoài \(R\). Đúng bài gia công túi (pocket) trên máy NC: dao chỉ được ăn phần vật liệu trong túi.

Chiều dài tour là chiều dài Euclid. Với chuyển động rectilinear, chiều dài \(L_1\) trùng chiều dài \(L_2\).

Khác bài của nhóm: robot của nhóm chiếm đúng một ô và chỉ đi trên ô tự do, không có bán kính dao. Gần nhất với trường hợp milling bằng hình vuông đơn vị, chuyển động rectilinear, trên đa giác rectilinear tọa độ nguyên. Khi đó tâm các pixel hợp thành một grid graph, và tour milling tối ưu chính là TSP tour trên đồ thị đó: một hành trình đóng thăm mọi đỉnh ít nhất một lần, được phép thăm lại.

## 2. Vì sao NP-hard

Các mệnh đề dưới đây lấy từ mục 1.2 và mục 3 của bài 2000.

**Lawn mowing NP-hard ngay trên đa giác đơn liên.**

- Định lý 1: lawn mowing trên miền đa giác liên thông là NP-hard khi dao là hình vuông đơn vị, cạnh song song trục.
- Hệ quả 1: vẫn NP-hard khi \(R\) là đa giác đơn, không lỗ.

Phác thảo phép quy dẫn trong bài, không phải phép quy dẫn của nhóm:

1. Xuất phát từ mạch Hamilton trên đồ thị hai phía phẳng, bậc tối đa 3. Bài này NP-hard.
2. Nhúng thành mạch Hamilton trên grid graph, theo cách Johnson và Papadimitriou dùng, và theo Itai, Papadimitriou, Szwarcfiter (Hamilton paths in grid graphs, *SIAM J. Comput.* 11, 1982). Grid graph \(G\) có \(m = O(n)\) đỉnh.
3. \(R\) là hợp của mọi hình vuông đơn vị đặt tại các đỉnh lưới của \(G\). Diện tích của \(R\) bằng \(m\).
4. Có tour lawn mowing dài \(m\) khi và chỉ khi \(G\) có mạch Hamilton. Tour dài \(m\) phủ hết diện tích \(m\) chỉ khi không phủ đè. Các dải phủ khi đó là các hình chữ nhật rộng 1, dài nguyên, và tương ứng một tour trên đỉnh lưới.
5. Để hết lỗ: nối các lỗ bằng khe rất hẹp (bài lấy bề rộng nhỏ hơn \(\delta/n\)). Tour tối ưu trên miền đã vá khe chỉ dài hơn tour trên miền có lỗ một lượng \(\varepsilon < 1\), nên không tạo thêm một đơn vị chiều dài mới. Vì vậy tính NP-hard giữ được trên đa giác đơn.

**Milling NP-hard khi đa giác có lỗ.** Trường hợp miền đơn liên (không lỗ) được bài 2000 ghi là còn mở. Không viết trong báo cáo rằng mọi milling đều NP-hard kể cả miền đơn liên.

Điểm dùng cho bài nhóm: phủ hết các ô của một grid graph bằng một đường đi ngắn nhất đã chứa bài Hamilton trên grid graph, và bài đó NP-complete ở dạng tổng quát. Cận dưới độ dài mà sheet đã chốt vẫn đúng và không cần độ khó: với \(N\) ô cần phủ, mọi path hợp lệ có \(\mathrm{length} \ge N - 1\). STC đạt cận này trên đúng tập ô nó phủ, vì path mở không lặp ô. Gap trên instance lớn so với \(N - 1\). Gap đúng \(L^\star\) chỉ tính được trên lưới rất nhỏ bằng solver (T42).

T26 sẽ viết phép quy dẫn của nhóm. Ghi chú này không thay T26. Khi viết T26, trích Itai và cộng sự cho Hamilton trên grid graph, và trích Arkin–Fekete–Mitchell cho bản hình học có dao cắt. Đừng gộp hai bài thành một định lý.

Bài 2000 còn cho xấp xỉ theo chiều dài, không theo số lần quay. Giữ lại chỉ để không trích nhầm: lawn mowing có \((3+\varepsilon)\)-xấp xỉ; milling có 2.5-xấp xỉ trong \(O(n \log n)\); grid graph đơn không có cut vertex có tour dài tối đa \(\frac{6}{5}N\), và tỷ lệ này chặt. Nhóm không cài các thuật toán xấp xỉ đó.

## 3. Số lần quay là bài khác

Tối thiểu chiều dài và tối thiểu số lần quay không cùng một định lý.

Lu và cộng sự nói coverage với chi phí quay là NP-hard, và trỏ tới hai bài: Arkin–Fekete–Mitchell 2000, cùng Arkin, Bender, Demaine, Fekete, Mitchell, Sethia, Optimal covering tours with turn costs, *SIAM J. Comput.* 35(3):531–566, 2005. Bài 2005 mới là bài đưa chi phí quay vào tour phủ. Ghi chú này chưa đọc lại chứng minh 2005. Trong báo cáo, câu “tối thiểu số lần quay là NP-hard” phải trích bài 2005, không trích một mình bài milling 2000.

## 4. TMSTC* giảm số lần quay bằng hình của cây

Nguồn: Junjie Lu, Bi Zeng, Jingtao Tang, Tin Lun Lam. TMSTC*: A Path Planning Algorithm for Minimizing Turns in Multi-Robot Coverage. *IEEE Robotics and Automation Letters* 8(8):5275–5282, 2023. DOI `10.1109/LRA.2023.3293319`. Bản arXiv `2212.02231` dùng cho ghi chú này. Tên đủ: Turn-minimizing Multirobot Spanning Tree Coverage Star. Mã công bố ở `github.com/CourierLo/TMSTC-Star`. Không copy mã đó.

Họ làm multi-robot, mở rộng MSTC* (Tang, Sun, Zhang, ICRA 2021), nền là STC của Gabriely và Rimon: ô thô \(2\times 2\), cây khung trên đồ thị ô thô, robot đi vòng quanh cây. Cùng kiểu ô thô với SPEC của nhóm. Họ có \(k\) robot và cân bằng thời gian robot chậm nhất. Nhóm chỉ có một robot, nên không cần bước chia việc cho nhiều robot.

Ý chính, Hình 3 trong bài: cùng một miền, cây ngẫu nhiên sinh nhiều chỗ quặt; cây ghép từ các thanh thẳng dài thì ít quặt. Robot chỉ phải quay ở chỗ nối giữa các thanh, không phải dọc một thanh thẳng.

Một **brick** là một hình chữ nhật trên đồ thị ô thô \(\mathcal{H}\): dãy ô thô tự do cùng hàng hoặc cùng cột, liên tiếp. Họ lát \(\mathcal{H}\) bằng ít brick nhất, brick không chồng, mọi ô thô tự do thuộc đúng một brick.

Cách lát: mỗi cạnh giữa hai ô thô tự do là một ứng viên để xóa vách, tức là nhập hai ô vào cùng brick. Không được xóa hai đoạn vuông góc chung đầu, vì khối chữ L không phải hình chữ nhật. Đồ thị \(\mathcal{I}\) có một đỉnh cho mỗi đoạn như vậy, và một cạnh nếu hai đoạn vuông góc chung đầu. Tập độc lập trên \(\mathcal{I}\) là một cách nhập hợp lệ. Nếu \(S\) là số ô thô tự do và \(T\) là kích thước tập độc lập thì số brick \(R = S - T\). Ít brick nhất tương đương tập độc lập lớn nhất.

\(\mathcal{I}\) là đồ thị hai phía (đoạn ngang chỉ kề đoạn dọc). Trên đồ thị hai phía, tập độc lập lớn nhất quy về matching lớn nhất, giải bằng luồng cực đại. Họ dùng Dinic, \(O(\sqrt{V}E)\). Bước này đa thức. Bước này không phải local search.

Sau khi có các brick, họ nối thành một cây bằng cạnh còn lại. Hàm \(f(\rho)\) đếm số lần quay quanh một đỉnh cây \(\rho\), theo bậc và hướng:

| Đỉnh trên cây | Số lần quay \(f(\rho)\) |
| --- | --- |
| Bậc 2, hai hàng xóm thẳng hàng | 0 |
| Bậc 2, hai hàng xóm không thẳng hàng | 2 |
| Bậc 1 hoặc bậc 3 | 2 |
| Bậc 4 | 4 |

Chi phí khi thêm cạnh \(e_{\rho_i\rho_j}\) là độ tăng của \(f\) ở hai đầu. Họ luôn lấy cạnh làm tổng chi phí tăng ít nhất, dùng union-find để không tạo chu trình, và nếu chi phí đã cũ thì tính lại rồi đẩy vào heap. Đây là greedy, không có chứng minh tối ưu toàn cục.

Bước cuối của họ mới là phần multi-robot: cải tiến MSTC*, cộng thời gian dừng để quay \(90^\circ\) vào chi phí cân bằng. Nhóm không làm bước này.

Thực nghiệm của họ so với MSTC*, DARP và phương pháp giảm số đường phủ của Vandermeulen, Groß và Kolling (ICRA 2019), trên bản đồ trong nhà, ngẫu nhiên, và map MovingAI (Denver, New York; benchmark Sturtevant). Họ báo ít lần quay hơn và thời gian phủ nhỏ hơn. Không lấy các số đó làm số của nhóm. E4a và T45 phải tự đo bằng evaluator của nhóm.

## 5. Mang sang bài của nhóm

Giữ lại cho STC và cho T45:

- Số lần quay phụ thuộc hình cây, không chỉ phụ thuộc số ô. Đây là lý do E4a so `dfs`, `bfs`, `prim_random`, `dfs_straight`.
- Đoạn thẳng trên cây là thứ cần thưởng. `dfs_straight` là phiên bản thô của brick: ưu tiên kéo dài một hướng trước khi quặt.
- Khi đổi một cạnh cây, tiêu chí nên là số lần quay của chu trình sub-cell, không phải độ dài. Độ dài STC trên tập ô được phủ đã nằm ở cận \(4m-1\) bước nếu không lặp ô. T45 không tối ưu độ dài.
- Greedy nối brick của TMSTC* là một baseline có lý cho local search: xuất phát từ một cây đã có nhiều đoạn thẳng, rồi hoán cạnh. Mỗi lần đánh giá phải dựng lại chu trình, đúng như SPEC đã ghi cho T45.

Không mang sang:

- Không cài multi-robot, matching, hay Dinic trong lõi STC. Lõi vẫn là cây khung tự viết.
- Không dùng số lần quay \(f(\rho)\) của họ làm metric chính thức. Evaluator của nhóm đếm `turns90` và `turns180` trên path ô nhỏ. \(f(\rho)\) chỉ là heuristic trên ô thô. Hai định nghĩa không bằng nhau: một góc trên ô thô có thể thành vài bước trên bốn sub-cell.
- Không nhét mã CourierLo/TMSTC-Star vào `src/`. Nếu sau này đối chiếu số liệu với bài của họ thì ghi nguồn và ghi rõ phần tự viết.

## Nguồn

1. E. M. Arkin, S. P. Fekete, J. S. B. Mitchell. Approximation algorithms for lawn mowing and milling. *Computational Geometry* 17(1–2):25–50, 2000. https://doi.org/10.1016/S0925-7721(00)00015-8
2. A. Itai, C. H. Papadimitriou, J. L. Szwarcfiter. Hamilton paths in grid graphs. *SIAM J. Comput.* 11(4):676–686, 1982. DOI `10.1137/0211056`. Trích theo bài (1) cho bước nhúng sang grid graph.
3. E. M. Arkin, M. A. Bender, E. D. Demaine, S. P. Fekete, J. S. B. Mitchell, S. Sethia. Optimal covering tours with turn costs. *SIAM J. Comput.* 35(3):531–566, 2005. Chưa đọc chứng minh. Chỉ ghi vì TMSTC* dùng bài này cho NP-hard của chi phí quay.
4. J. Lu, B. Zeng, J. Tang, T. L. Lam. TMSTC*: A Path Planning Algorithm for Minimizing Turns in Multi-Robot Coverage. *IEEE RA-L* 8(8):5275–5282, 2023. https://doi.org/10.1109/LRA.2023.3293319. arXiv:2212.02231.
