# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng là OpenAI Codex. Theo thông tin học viên cung cấp, giảng viên đã cho phép dùng công cụ này cho bài lab.
- Codex hỗ trợ triển khai CP1–CP5 và thử thách mở, tạo bản nháp báo cáo dựa trên kết quả thực thi, chạy kiểm thử và chuẩn bị commit. Phần dự đoán được ghi trước lượt chạy pipeline.

## 2. Kiểm chứng độc lập

- Codex kiểm chứng độc lập bằng cách nạp trọng số từ `candidate_v2.json`, áp ngưỡng 0,45 và đếm trực tiếp trên tập kiểm định theo cảnh. Mô hình bắt được 58/60 ca dương đêm mưa, 175/180 ca dương ban ngày và báo nhầm 9/180 ca âm ban ngày. Các số đếm khớp với Recall 96,67% đêm mưa và FPR 5,00% ban ngày.
- Phép tính tay `(672 + 12 × 15)² / (672 + 12 × 15²)` cho ESS 215,27, khớp kết quả của CP3. Ca kiểm thử B4 cũng xác nhận ECE có trọng số bằng `0,9 × 0,15 + 0,1 × 0,95 = 0,23`.
- Lần chấm thử đầu tiên phát hiện thử thách mở nhận sai số giá trị trả về từ `sanitize_sim_pool`. Hàm trả về cả thống kê làm sạch. Sau khi sửa lời gọi, lượt chấm thử đạt 70/70.
