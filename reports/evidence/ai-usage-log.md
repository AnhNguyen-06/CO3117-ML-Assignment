# Nhật ký dùng công cụ AI

Đề cương CO3117 §5.4 chỉ cho dùng công cụ AI để tìm tài liệu, tham khảo ý tưởng, kiểm tra ngữ pháp, gợi ý cách trình bày; không được nộp sản phẩm do AI tạo ra toàn bộ hoặc phần lớn nội dung; dùng thì phải ghi rõ công cụ và cách dùng. Ai dùng thì thêm một dòng. Mục 11 và mục References của báo cáo lấy từ bảng này. Theo Tuấn Anh (18/10/2026), thầy Lân đã cho phép trên lớp dùng AI để viết code cho BTL; lời cho phép này chưa có bằng văn bản.

| Ngày | Người | Công cụ | Dùng làm gì | Phần nhóm tự làm |
|---|---|---|---|---|
| 18/09–26/09/2026 | Tuấn Anh | Claude (Anthropic) | đọc đề, khảo sát dataset, soạn kế hoạch nhóm và email hỏi thầy; chạy thử TabNet và vài mô hình đối chứng trên Kick để kiểm tính khả thi | chọn phạm vi, dataset, phân công; số chạy thử không đưa vào báo cáo |
| 26–27/09/2026 | Tuấn Anh | Claude (Anthropic) | dựng khung repo (thư mục, README khung, `.gitignore`, template PR, mẫu biên bản, file nhật ký); soạn bốn file hướng dẫn theo tuần ở `docs/huong-dan/` | toàn bộ code, thí nghiệm, hình và chữ trong báo cáo |
| 18/10/2026 | Tuấn Anh | Claude (Anthropic) | rà tiến độ repo (commit, PR, minh chứng); lập lại lịch sáu tuần từ 19/10, cắt phần "có thì tốt"; viết lại `docs/huong-dan/` và mục lịch của kế hoạch nhóm | quyết định cắt phạm vi; toàn bộ code, thí nghiệm, hình và chữ trong báo cáo |
| 18/10/2026 | Tuấn Anh | Claude (Anthropic) | viết `modules/data_download.py`, `configs/datasets.yaml` và `tests/test_data_download.py`; chạy tách test một lần (phân tầng, 20%, seed 2026) ra `configs/split_kick.json` (`TA-1.1`) | chạy thử trên Colab (Tuấn Anh) |
| 19/10/2026 | Tuấn Anh | Claude (Anthropic), Codex (OpenAI) | review PR #2 và #3 trước khi merge; sửa `modules/data_download.py` (`holdout_split` kiểm thêm số nhãn 1 của tập test), `tests/test_data_download.py`, đoạn về AI trong `docs/huong-dan/README.md`, một dòng trong `docs/huong-dan/thanh.md` và bảng này | quyết định merge (Tuấn Anh); chạy thử trên Colab (Tuấn Anh) |
