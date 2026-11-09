# Việc của Anh (Quang Anh): repo, notebook, mã hoá và đặc trưng, so sánh cuối, đóng gói

Lịch 10/11 – 17/11/2026. Bản gốc: [GIAO-VIEC.md](../GIAO-VIEC.md); quy tắc: [QUY-UOC.md](../QUY-UOC.md). Có chỗ khác nhau thì theo hai file đó.

## Tóm tắt

- **File sở hữu:** runner (`experiment_runner.py`, `pipeline_slots.py`, `grid_expansion.py`, `results_store.py`, `model_registry.py`), `config.py`, `data_download.py`, `encoding.py`, `feature_engineering.py`, `evaluation.py`, `plotting.py`, `feature_io.py` (mới); `notebooks/kick_pipeline.ipynb`; trong `configs/kick.yaml` là khoá chung, `defaults`, `grid.E0`, `E2`, `E8`; `README.md`, `requirements.txt`.
- **Thí nghiệm:** E0 (mức sàn), E2 (mã hoá), E8 (đặc trưng thống kê), E6 của Dummy và bảng tổng hợp.
- **Báo cáo:** mục 3 (thiết kế pipeline), 4.2 (E2, E8), 5 (so sánh cuối), 7 (kết luận).
- **Việc khác:** README, repo public, tag, Run all, zip, Release file đặc trưng.
- **PR của bạn do Thành duyệt. Bạn duyệt PR của Bảo** (trong ngày), và kiểm PR `giam-tai` của Thành.

## Mốc và họp

| Mốc | Hạn | Phần của bạn |
|---|---|---|
| M1a: chốt preprocessing | T5 12/11, họp 21:00 | E0, E2, E8 đã merge; PR `defaults` merge trước T6 13/11, 10:00 |
| M1b: xong CV mô hình | T7 14/11, 23:59 | `feature_io.py` đã merge; nháp 3, 4.2 |
| M2: kết quả test, nháp báo cáo | T2 16/11, họp 21:00 | E6 Dummy, bảng so sánh cuối, Release, README, nháp 5, 7 |
| M3: hoàn tất bài | T3 17/11, 21:00 | tag `v1.0`, Run all, zip gửi Thành 20:00 |

Họp: T3 10/11 21:00 (khởi động), T5 12/11 21:00 (M1a, bạn chốt `defaults`), T2 16/11 21:00 (M2, chốt % đóng góp).

## Checklist

Hạn của việc có PR là hạn **mở PR**.

### M1a (T3 10/11 – T5 12/11)

- [ ] **AN1.1. Repo** — hạn T3 10/11
  - Repo ở `AnhNguyen-06`; địa chỉ trong notebook và README đúng; Thành, Bảo có quyền Write.
  - **Giữ** bảo vệ nhánh `main` (cần 1 approval). Xong khi: không ai push thẳng được `main`.
- [ ] **AN1.2. Sửa dòng nhật ký AI ngày 09/11** của bạn trong `reports/evidence/ai-usage-log.md` — hạn T3 10/11
  - Dòng đang mất dấu ("ch?t b? quy t?c …"); ghi lại bằng UTF-8. Xong khi: đọc được trên GitHub.
- [ ] **AN1.3. E0, E2, E8** — mở PR T5 12/11, 12:00
  - E0 chạy lại (cấu hình đã bỏ `feature_selection`); số E0 của LR giữ khoảng 0,655.
  - E2: one-hot (`min_frequency` 10), ordinal, target × LR (3). Ghi số cột sau mã hoá và thời gian fit.
  - E8: không thêm / `price_ratios` / `group_stats` / cả hai × LR, RF (8), không bật `usage`. Bàn giao CSV, cấu hình, nguồn chạy của phần đã chạy local và xác nhận tái lập.
  - RF của E2 đã chạy: bàn giao kèm, ghi rõ "tham khảo", không nằm trong lưới bắt buộc.
  - Đầu ra: `E0.csv`, `E2.csv`, `E8.csv`, hình; 3–5 câu mỗi đợt. Thành approve.
- [ ] **AN1.4. Notebook** — mở PR T5 12/11
  - Hình `plot_ablation` dưới mỗi đợt; Run all bản dev (`FULL_RUN = False`), ghi thời gian chạy. PR xoá output.
- [ ] **AN1.5. Chốt `defaults` cuối** — mở PR T5 12/11, 23:59; merge trước T6 13/11, 10:00
  - Trong họp 12/11, từ lựa chọn thắng của E1a, E2, E3, E4, E8: F1-macro CV cao nhất; chênh dưới một fold std thì giữ cách đơn giản hơn.
  - Ghi lý do từng khoá (biên bản và mô tả PR). Thành duyệt ngay để E5 chạy được.
- [ ] **AN1.6. Duyệt PR của Bảo** (TabNet, E3, E4, cấu hình TabNet) — trong ngày
  - PR TabNet: kiểm chỉ có file TabNet, không mang `cleaning.py`, `missing.py`, `decision.py`, `models_mlp.py`, `mlp.csv`; `pytest -q` đạt.
- [ ] Kiểm chuyên môn và quy trình PR `giam-tai` của Thành (T3 10/11).

### M1b (T6 13/11 – T7 14/11)

- [ ] **AN2.1. `feature_io.py`** — mở PR T6 13/11
  - Lưu ma trận sau tiền xử lý của cấu hình cuối: `build_pipeline(...)[:-1]`, fit trên train, test chỉ `transform`.
  - `.h5` dạng CSR (`h5py`: `data`, `indices`, `indptr`, `shape`), nhãn ở `.npy`. Có test đọc lại đúng shape.
- [ ] **AN2.2. Nháp mục 3 và 4.2** — hạn T7 14/11
  - Mục 3: sơ đồ pipeline, các khoá cấu hình, CV 5 fold, tập test cố định. Mục 4.2: E2, E8.

### M2 (CN 15/11 – T2 16/11)

- [ ] **AN3.1. E6 cho Dummy**: gọi thẳng `final_eval` (không có E5) → `reports/results/E6/dummy.csv` — hạn CN 15/11
- [ ] **AN3.2. Bảng so sánh cuối** trong notebook — mở PR T2 16/11, 12:00
  - Gộp `reports/results/E6/*.csv` thành `E6_final.csv`; bảng accuracy, precision, recall, F1 lớp kick, F1-macro, ROC-AUC, thời gian fit.
  - Confusion matrix của LR, SVM, RF, TabNet → `reports/figures/E6_confusion.png`. Thêm ô TabNet do Bảo gửi.
  - Xong khi: Run all trên runtime mới đạt.
- [ ] **AN3.3. Release đặc trưng** — hạn T2 16/11
  - Chạy `feature_io.py` trên cấu hình cuối; đưa `.h5`, `.npy` lên GitHub Release `features-v1` cùng file `.npy` của Bảo (file không commit). Link ghi vào README.
- [ ] **AN3.4. README** đủ mục đề §5 — hạn T2 16/11
  - Môn, mã môn, học kỳ, năm học; giảng viên; thành viên (mỗi người tự điền họ tên, MSSV, email); mục tiêu; cách chạy; cấu trúc thư mục; link báo cáo, Colab, Release.
  - Xong khi: không còn TODO, trừ link báo cáo.
- [ ] **AN3.5. Nháp mục 5 và 7**, gửi nhóm trước họp — hạn T2 16/11, 18:00
  - Mục 7 có giới hạn: một seed, một tập test, lưới nhỏ; mỗi người góp 2–3 ý trong họp.
  - Giờ công tuần vào `reports/evidence/hours/quang-anh.csv`.

### M3 (T3 17/11)

- [ ] **Duyệt PR `report.pdf`** của Bảo (approve trước 17:00).
- [ ] **AN4.1. Phát hành** — xong 19:00
  - Repo public; `REF = "v1.0"` trong notebook (qua PR); gắn tag `v1.0` sau khi `report.pdf` đã merge.
  - Run all trên runtime mới, không secret, clone ẩn danh; ghi thời gian chạy và phiên bản thư viện vào README.
- [ ] **AN4.2. Đóng zip** `CO3117_CC02_Group09.zip` — gửi Thành trước 20:00
  - `notebooks/` (bản đã chạy, giữ output), `modules/`, `reports/` (có `report.pdf`), `features/` (file trên Release).
  - Giờ công cuối.

## Nhắc

- Không push thẳng `main`, không tự merge; nhánh có mã việc, chỉ stage file của việc đó.
- Notebook là của bạn: người khác gửi ô cần thêm qua PR.
- Run all lỗi trên runtime mới: `requirements.txt` chỉ pin `pytorch-tabnet`; `FULL_RUN = False` đọc CSV đã có; thử từ M2, không đợi ngày cuối.
- Dùng AI thì thêm một dòng vào `reports/evidence/ai-usage-log.md`.
