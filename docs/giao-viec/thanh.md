# Việc của Thành: thiếu dữ liệu, ba mô hình truyền thống, minh chứng, nộp bài

Lịch 10/11 – 17/11/2026. Bản gốc: [GIAO-VIEC.md](../GIAO-VIEC.md); quy tắc: [QUY-UOC.md](../QUY-UOC.md). Có chỗ khác nhau thì theo hai file đó.

## Tóm tắt

- **File sở hữu:** `eda.py`, `cleaning.py`, `missing.py`, `models_linear.py`, `models_tree.py`; trong `configs/kick.yaml` là `grid.E1a` và `models.*`; thư mục `reports/evidence/`.
- **Thí nghiệm:** E1a (điền thiếu), E5 (LR, LinearSVC, RF), E6 của ba mô hình đó.
- **Báo cáo:** mục 2 (EDA), 4.1 (E1a, E1b), 4.4 (E5), 8 (Teamwork).
- **Việc khác:** biên bản họp, báo cáo tiến độ, theo dõi LMS, nộp bài.
- **PR của bạn do Bảo duyệt. Bạn duyệt PR của Anh** (trong ngày).

## Mốc và họp

| Mốc | Hạn | Phần của bạn |
|---|---|---|
| M1a: chốt preprocessing | T5 12/11, họp 21:00 | E1a đã merge; duyệt PR `defaults` của Anh trước T6 13/11, 10:00 |
| M1b: xong CV mô hình | T7 14/11, 23:59 | E5 ba mô hình đã merge, chạy trên `defaults` cuối |
| M2: kết quả test, nháp báo cáo | T2 16/11, họp 21:00 | E6 ba mô hình; nháp 2, 4.1, 4.4 |
| M3: hoàn tất bài | T3 17/11, 21:00 | mục 8; kiểm zip; nộp nếu nơi nộp đã mở |

Họp: T3 10/11 21:00 (khởi động), T5 12/11 21:00 (M1a), T2 16/11 21:00 (M2, chốt % đóng góp). Bạn ghi biên bản theo `reports/evidence/meetings/_template.md`, lưu trong 24 giờ.

## Checklist

Hạn của việc có PR là hạn **mở PR**.

### M1a (T3 10/11 – T5 12/11)

- [ ] **TH1.1. Đưa `giam-tai` vào `main`** — hạn T3 10/11
  - Push nhánh, mở PR `giam-tai` → `main`. Anh kiểm chuyên môn và quy trình, Bảo approve.
  - Xong khi: PR merge; ba người pull về, `pytest -q` đạt.
- [ ] **TH1.2. LMS và đăng ký nhóm** — hạn T3 10/11
  - Xem hạn nộp, nơi nộp, lịch báo cáo tiến độ (đề §7); ghi nguồn và ngày xem vào biên bản.
  - Kiểm Google Sheet đăng ký nhóm còn đúng 3 tên (đề §6), chụp ảnh.
  - Hạn sớm hơn 17/11 thì báo nhóm ngay.
- [ ] **TH1.3. E1a** — mở PR T4 11/11
  - `run_batch("E1a", cfg, X_train, y_train, run_by="Thành")`: mean, median, iterative × LR (3 cấu hình).
  - Đầu ra: `reports/results/E1a.csv`, `reports/figures/E1a_imputer.png` (có thanh sai số).
  - 3–5 câu: đặt cạnh E1b (RMSE) để xem khôi phục tốt hơn có làm F1 tốt hơn không. Hoà thì giữ median.
  - Xong khi: 3 dòng trong CSV; Bảo approve, đã merge.
- [ ] **TH1.4. Duyệt PR của Anh** (E0, E2, E8, notebook, `defaults`) — trong ngày
  - Kiểm cấu hình, nguồn số, tên file, không xoá dòng cũ; chạy test phù hợp.
- [ ] **TH1.5. Biên bản** họp 10/11 và 12/11 (`meetings/2026-11-10.md`, `2026-11-12.md`) — hạn T6 13/11
  - Biên bản 12/11 ghi `defaults` cuối và lý do từng khoá.

### M1b (T6 13/11 – T7 14/11)

- [ ] **TH2.1. E5 cho ba mô hình** — mở PR T7 14/11, 18:00
  - Chỉ chạy **sau khi PR `defaults` đã merge**: `git pull` trước.
  - Chạy `E5-random_forest` (8) trước vì chậm nhất, rồi `E5-logreg` (8), `E5-linear_svm` (6).
  - Đầu ra: `E5-logreg.csv`, `E5-linear_svm.csv`, `E5-random_forest.csv`; hình F1-macro theo `C` cho LR và SVM, theo cấu hình cho RF.
  - Xong khi: 22 dòng trên `defaults` cuối; ghi cấu hình thắng; Bảo approve.
  - RF quá lâu: bỏ trục `min_samples_leaf` (còn 4 cấu hình), ghi rõ trong báo cáo.
- [ ] **TH2.2. Nháp mục 2 và 4.1** trong lúc E5 chạy — hạn T7 14/11
  - Mục 2 dùng các `eda_*.csv`, hình và `eda_findings_decisions.md` đã có.
  - Mỗi đợt có bảng hoặc hình mean ± std và 3–5 câu.

### M2 (CN 15/11 – T2 16/11)

- [ ] **TH3.1. E6 cho LR, SVM, RF** — mở PR CN 15/11, 18:00
  - Dùng đoạn code ở mục 7 của [GIAO-VIEC.md](../GIAO-VIEC.md) (chỉ xét dòng E5 chạy trên `defaults` cuối).
  - Mỗi mô hình đánh giá test **đúng một lần**.
  - Đầu ra: `reports/results/E6/<mô hình>.csv`, `reports/results/preds/<mô hình>.csv` (3 cặp file).
- [ ] **TH3.2. Hình diễn giải** — hạn T2 16/11
  - `reports/figures/E6_rf_importance.png` (độ quan trọng đặc trưng RF), `E6_logreg_coef.png` (hệ số LR lớn nhất theo trị tuyệt đối).
- [ ] **TH3.3. Nháp mục 4.4** (E5, có bảng cấu hình thắng); tổng hợp giờ công tuần vào `reports/evidence/hours/thanh.csv` — hạn T2 16/11
- [ ] **TH3.4. Biên bản họp 16/11** (kết quả E6, ý cho mục 7, % đóng góp); nộp báo cáo tiến độ nếu lịch LMS rơi vào tuần này — hạn T3 17/11

### M3 (T3 17/11)

- [ ] **TH4.1. Mục 8 Teamwork** — gửi Bảo trước 10:00
  - Bảng phân công, % đóng góp đã chốt 16/11 (ba số cộng lại 100%).
  - Ghi việc Tuấn Anh rút môn ngày 06/11 và phần bạn ấy đã làm (runner, cấu hình, E0, notebook khung).
  - Dẫn link các biên bản và ảnh họp.
- [ ] **TH4.2. Duyệt PR `report.pdf`** cùng Anh, đọc chéo các mục mình không viết — trước 16:00
  - Xong khi: mọi số khớp CSV.
- [ ] **TH4.3. Kiểm zip và nộp** — trước 21:00
  - Nhận zip từ Anh lúc 20:00; giải nén thử: đủ `notebooks/`, `modules/`, `reports/`, `features/`; PDF mở được.
  - Nơi nộp đã mở thì nộp, chụp màn hình gửi nhóm; chưa mở thì giữ zip, nộp muộn nhất hạn LMS.
  - Giờ công cuối.

## Nhắc

- Không push thẳng `main`, không tự merge; nhánh có mã việc (ví dụ `exp/TH1.3-e1a`), chỉ stage file của việc đó.
- Không chạy E5 trên `defaults` v0. Nếu M1a trễ thì E5 trễ theo.
- Tập test chỉ dùng ở TH3.1.
- Dùng AI thì thêm một dòng vào `reports/evidence/ai-usage-log.md`.
