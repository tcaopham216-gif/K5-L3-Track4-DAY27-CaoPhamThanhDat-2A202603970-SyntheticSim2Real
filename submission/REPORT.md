# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV** 2A202603970
- **Họ và tên** Cao Phạm Thành Đạt
- **Lớp** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Chia theo khung ảnh hưởng thế nào đến Recall đêm mưa? | Recall tăng vì các khung cùng cảnh chia sẻ bối cảnh và dấu hiệu thị giác. |
| 2 | Điều gì xảy ra khi trộn dữ liệu sinh chưa lọc? | Recall đêm mưa có thể tăng nhờ thêm ca hiếm, nhưng nhiễu nhãn sẽ hạn chế mức cải thiện. Recall ban ngày có thể giảm khi ngân sách cho mẫu thật giảm. |
| 3 | Lặp 24 khung 15 lần có tương đương 360 khung mới không? | Các lượt lặp giữ nguyên thông tin của 24 khung. ESS của toàn tập sẽ thấp hơn số lượt danh nghĩa. |
| 4 | Randomization rộng hay căn theo thống kê log thật sẽ tốt hơn? | Targeted DR sẽ cho Recall đêm mưa cao hơn nhờ giữ biên độ và tỷ lệ mất tín hiệu gần miền thật. |
| 5 | Chỉ số nào cảnh báo quên nhóm cũ ở α = 0,85? | F1 ban ngày sẽ giảm nếu Precision hoặc Recall giảm. Theo dõi riêng Recall ban ngày để phát hiện bỏ sót. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Chia theo cảnh cho Recall `day_clear` 98,89%, Recall `night_rain` 40,00% và macro Recall 82,64%.
- Chia theo khung cho Recall `night_rain` 90,91%. Chênh lệch là +50,91 điểm phần trăm. Cả 432 khung kiểm định trong cách chia này đến từ 216 cảnh cũng có mặt trong tập huấn luyện. Cách chia theo cảnh có 0 cảnh chung.
- Recall tổng vẫn đạt 86,60% khi chia theo cảnh, vì `day_clear` chiếm 360/612 khung và 180/306 mẫu dương. Điểm gộp do đó làm nhẹ ảnh hưởng của 36/60 ca dương bị bỏ sót trong đêm mưa. Hai cách chia cũng có thành phần huấn luyện khác nhau, nên mức chênh đo được mô tả hai cấu hình của lab. [Biểu đồ CP1](../results/fig_cp1_slices.png)

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | 640 | Qua cổng kiểm chứng độc lập trước khi so cosine. |
| Bị loại do thiếu vật, lệch hộp, vật ma | 71, 71, 73. Giữ 425/640 (66,41%). | Trên 60 mẫu kiểm tay, cả 40 mẫu được giữ đều sạch và cả 20 mẫu lỗi đều bị loại. |
| Rò rỉ tập kiểm định và gần trùng | Loại 18 mẫu rò rỉ rồi loại 87 mẫu gần trùng. Còn 320. | Bước chọn mẫu bất định cao giữ 140/320 theo ngân sách của CP3. CP5 dùng đủ 320 mẫu đã qua lọc và khử trùng. |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | 215,27 | Có 852 lượt danh nghĩa, gồm 672 khung thường và 12 khung đêm mưa có trọng số 15. 852 mẫu độc lập cùng trọng số sẽ cho ESS 852. |

Kish ESS là `(672 + 12 × 15)² / (672 + 12 × 15²) = 215,27`. Tăng trọng số làm mẫu hiếm ảnh hưởng nhiều hơn trong huấn luyện, nhưng mỗi lượt lặp vẫn dùng cùng đặc trưng và nhãn nên độ đa dạng cảnh giữ nguyên. [Phễu CP3](../results/fig_cp3_funnel.png)

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

Log đêm mưa chưa gán nhãn cho tỷ lệ rớt tín hiệu 19,73% và khoảng cách L2 giữa hai vector trung bình theo kênh là 9,124. Bước làm sạch giữ 407/420 mẫu mô phỏng, sau khi loại 9 mẫu có giá trị không hữu hạn và 4 mẫu có biên độ vượt ngưỡng.

| Cấu hình | Recall đêm mưa | Recall ban ngày | F1 ban ngày |
|---|---:|---:|---:|
| `real_only` | 40,00% | 98,89% | 98,89% |
| `raw_sim` | 55,00% | 44,44% | 54,98% |
| `wide_dr` | 65,00% | 97,78% | 98,05% |
| `targeted_dr` | 95,00% | 97,78% | 97,78% |

`raw_sim` có độ lệch tâm và biên độ lớn ở các kênh đêm mưa, đồng thời thiếu rớt tín hiệu kiểu cảm biến thật. Vì vậy tín hiệu mà head học từ sim khó chuyển sang log thật. `wide_dr` dùng dropout 78% và jitter ±340%, làm mất hoặc biến dạng nhiều tín hiệu phân lớp. Targeted DR căn chỉnh thống kê từng kênh trên phần tử còn tín hiệu rồi mới áp dropout. Cách này tăng Recall đêm mưa 40,00 điểm phần trăm so với `raw_sim`. [Biểu đồ CP4](../results/fig_cp4_sim_dr.png)

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

Chọn **α = 0,30** ở ngưỡng mặc định 0,50. F1 và Recall ban ngày phải đạt ít nhất 94,89%, tức thấp hơn baseline tối đa 4,00 điểm phần trăm. Các mức 0,45, 0,65 và 0,85 đều vi phạm cả hai điều kiện. Sau hiệu chuẩn, `det-v2` dùng ngưỡng **0,45**, với FPR ban ngày **5,00%**, đúng 9/180 mẫu âm. ECE trên xác suất dự đoán là 0,05394.

| Cấu hình cùng ngân sách | Recall đêm mưa | F1 ban ngày |
|---|---:|---:|
| `v1`, α = 0 | 40,00% | 98,89% |
| Trộn chưa lọc, α = 0,30 | 50,00% | 76,33% |
| Lặp đêm mưa thật ×15 | 78,33% | 97,79% |
| `det-v2` đã lọc và Targeted DR, α = 0,30, ngưỡng 0,50 | 95,00% | 96,36% |
| `det-v2` bàn giao, ngưỡng 0,45 | 96,67% | 96,15% |

Tập kiểm tra bị trộn lấy 240 mẫu sinh trực tiếp từ kho đã dùng để huấn luyện và 60 mẫu thật. Điểm Recall gộp trên tập này ưu ái miền sinh và che khuất tổn thất ban ngày. Nếu tối đa hóa chỉ số đó, α = 0,85 cho 97,35% so với 93,38% ở α = 0,30. Trên tập kiểm định thật, F1 ban ngày ở α = 0,85 chỉ còn 83,33%, thấp hơn sàn 94,89%. [Biểu đồ CP5](../results/fig_cp5_mixing.png)

| Lỗi | Vị trí và tác động |
|---|---|
| B1 | `audit.optimism_gap` trừ ngược dấu, khiến điểm thổi phồng dương xuất hiện thành âm. |
| B2 | `label_trust.box_area` nhân hai cạnh âm ra diện tích dương, làm sai IoU của hộp không hợp lệ hoặc không giao. |
| B3 | `sim_adapt.channel_mean_std` dùng thống kê gộp, nên không sửa đúng độ lệch của từng kênh. |
| B4 | `mixing.expected_calibration_error` cho các bin trọng số bằng nhau, khiến một bin thưa có ảnh hưởng như bin đông mẫu. |

Hàm thử thách mở `build_v2_recipe` thử các nguồn đã lọc, nhiều tỷ lệ trộn và độ phạt L2. Trọng số lớp được điều chỉnh có giới hạn trong nguồn tổng hợp. Hàm hiệu chuẩn logit trên tập kiểm định thật và chọn ngưỡng dựa trên F1 đêm mưa quanh ngưỡng, có phạt nếu F1 ban ngày xuống dưới sàn. Trên fixture công khai P1 và P2, hàm đạt 15/15 điểm preview. Kết quả E1–E5 còn chờ gói Release Pack.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

1. **Đúng.** Recall đêm mưa tăng từ 40,00% lên 90,91% khi 100% khung kiểm định chia theo khung có cảnh trùng bên huấn luyện.
2. **Đúng về chiều.** Trộn chưa lọc tăng Recall đêm mưa 10,00 điểm lên 50,00%, nhưng Recall ban ngày giảm từ 98,89% xuống 71,67%. Ở cùng α = 0,30, gói đã lọc và căn chỉnh lại đạt 95,00% Recall đêm mưa. Đối chứng trộn bừa thay đổi cả lọc nhãn lẫn hiệu chỉnh sim nên không quy toàn bộ chênh lệch cho riêng lỗi nhãn.
3. **Đúng.** ESS chỉ 215,27 trên 852 lượt danh nghĩa. Lần chạy cá nhân có 12 khung đêm mưa thật trong tập huấn luyện, so với 24 khung của ví dụ trong câu hỏi.
4. **Đúng.** Targeted DR đạt 95,00% Recall đêm mưa, cao hơn 30,00 điểm so với wide DR và giữ Recall ban ngày ở 97,78%.
5. **Đúng.** Ở α = 0,85, cả F1 lẫn Recall ban ngày xuống 83,33%, dù Recall đêm mưa lên 100,00%. Điều kiện bảo vệ đã loại cấu hình này.

Ở Buổi 13, chạy lại cùng các đoạn log thật chưa dùng trong huấn luyện hay chọn ngưỡng, tách theo cảnh và tuyến. So sánh `det-v1` và `det-v2` theo lượt bỏ sót người đi bộ hoặc xe đạp trong đêm mưa, báo động giả ban ngày và hệ quả trong phát lại vòng kín, như phanh oan và thời gian phản ứng. Giữ nguyên ngưỡng 0,45 trong lượt đánh giá và áp cổng phát hành đã xác định trước trên từng lát cắt.
