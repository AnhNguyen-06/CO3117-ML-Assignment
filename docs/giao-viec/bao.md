# Việc của Bảo: pipeline deep learning, co giãn và PCA, báo cáo

Lịch 10/11 – 17/11/2026. Bản gốc: [GIAO-VIEC.md](../GIAO-VIEC.md); quy tắc: [QUY-UOC.md](../QUY-UOC.md). Có chỗ khác nhau thì theo hai file đó.

## Tóm tắt

- **File sở hữu:** `scaling_reduction.py`, `tabnet_data.py`, `tabnet_pipeline.py`, `tabnet_experiments.py`; trong `configs/kick.yaml` là `grid.E3`, `E4`, `tabnet`; khung và bản PDF của báo cáo.
- **Thí nghiệm:** E3 (co giãn), E4 (PCA), E7 (TabNet: validation và test).
- **Báo cáo:** mục 1, 4.3 (E3, E4), 6 (TabNet), 9 (AI usage), References; dựng khung, ghép, xuất PDF.
- **Việc khác:** biểu diễn TabNet `.npy`.
- **PR của bạn do Anh duyệt. Bạn duyệt PR của Thành** (trong ngày), kể cả PR `giam-tai`.

## Mốc và họp

| Mốc | Hạn | Phần của bạn |
|---|---|---|
| M1a: chốt preprocessing | T5 12/11, họp 21:00 | E3, E4 đã merge; PR TabNet đã mở; khung báo cáo |
| M1b: xong CV mô hình | T7 14/11, 23:59 | TabNet trên `main` với cấu hình cuối; nháp 1, 4.3 |
| M2: kết quả test, nháp báo cáo | T2 16/11, họp 21:00 | TabNet trên test, `.npy`, nháp 6 |
| M3: hoàn tất bài | T3 17/11, 21:00 | ghép báo cáo, `report.pdf` merge trước 17:00 |

Họp: T3 10/11 21:00 (khởi động), T5 12/11 21:00 (M1a, mang lựa chọn thắng của E3, E4), T2 16/11 21:00 (M2, chốt % đóng góp).

## Checklist

Hạn của việc có PR là hạn **mở PR**.

### M1a (T3 10/11 – T5 12/11)

- [ ] **BA1.1. Đưa TabNet lên `main` qua PR riêng** — mở PR T4 11/11
  - Cập nhật PR #17 hoặc mở PR mới. Từ nhánh `bao` chỉ lấy file TabNet:
    ```bash
    git checkout origin/bao -- modules/tabnet_data.py modules/tabnet_pipeline.py modules/tabnet_experiments.py reports/results/E7.csv
    ```
  - **Không** mang `cleaning.py`, `missing.py` (bản trên `main` mới hơn), `decision.py`, `models_mlp.py`, `mlp.csv`. Các phần này để nguyên trên nhánh cũ.
  - Xong khi: Anh approve; `pytest -q` đạt; import được trong notebook.
- [ ] **BA1.2. E3 và E4** — mở PR T5 12/11, 12:00
  - E3: none, standard, MinMax [0, 1], MinMax [−1, 1] × LR, LinearSVC (8). Hoà thì giữ standard.
  - E4: PCA trên khối cột số: không, 90%, 95% × LR, LinearSVC, RF (9). Chỉ dùng PCA nếu F1 không giảm quá một fold std.
  - Đầu ra: `E3.csv`, `E4.csv`, hình, bảng số thành phần PCA giữ lại ở 90% và 95%; 3–5 câu mỗi đợt.
  - Xong khi: 17 dòng; Anh approve.
- [ ] **BA1.3. Khung báo cáo** (Google Docs hoặc Overleaf) — hạn T4 11/11
  - Theo khung 9 mục ở mục 6 của [GIAO-VIEC.md](../GIAO-VIEC.md); dưới mỗi mục ghi tên người viết; cả ba mở và sửa được; gửi link nhóm.
- [ ] **BA1.4. Duyệt PR của Thành** (`giam-tai`, E1a, sau đó E5, E6) — trong ngày
  - Đọc diff, kiểm cấu hình, nguồn số, không xoá dòng cũ.

### M1b (T6 13/11 – T7 14/11)

- [ ] **BA2.1. Cấu hình TabNet cuối** — mở PR T6 13/11
  - Chọn từ 7 lần chạy trong `E7.csv` theo AUC và F1-macro trên **validation** (không nhìn test); ghi vào khối `tabnet`.
  - Vẽ đường loss train và AUC validation theo epoch → `reports/figures/E7_curves.png`.
  - Ghi rõ: E7 chỉ có một lần validation, không có fold std (số 0 trong CSV không có nghĩa là ổn định).
- [ ] **BA2.2. Nháp mục 1 và 4.3** (E3, E4) — hạn T7 14/11
  - Mỗi đợt có bảng hoặc hình mean ± std và 3–5 câu.

### M2 (CN 15/11 – T2 16/11)

- [ ] **BA3.1. TabNet trên test, đúng một lần** — mở PR CN 15/11, 18:00
  - Dùng cấu hình chốt ở BA2.1.
  - `reports/results/E6/tabnet.csv`, cùng tên cột với `final_eval`: `accuracy_default`, `precision_kick_default`, `recall_kick_default`, `f1_macro_default`, `roc_auc_default`, `fit_time_s`.
  - `reports/results/preds/tabnet.csv`: `test_idx`, `y_true`, `score`, `pred_default`.
  - Gửi Anh ô notebook qua PR. Xong khi: Anh gộp được vào bảng cuối.
- [ ] **BA3.2. Biểu diễn TabNet** (đầu ra encoder cho train và test) lưu `features/tabnet_*.npy`, giao Anh đưa lên Release — hạn CN 15/11
  - Shape khớp số dòng train/test.
- [ ] **BA3.3. Nháp mục 6** — hạn T2 16/11
  - TabNet so với mô hình truyền thống tốt nhất trên **cùng tập test**: metric, thời gian huấn luyện, nhận xét. TabNet thua cũng là kết quả hợp lệ.
  - Giờ công tuần vào `reports/evidence/hours/bao.csv`.

### M3 (T3 17/11)

- [ ] **BA4.1. Ghép báo cáo** — xong 12:00
  - Nhận mục 8 từ Thành lúc 10:00. Viết mục 9 (AI usage, lấy từ `ai-usage-log.md`) và References.
  - Trang đầu có link GitHub và Colab; hình và bảng đánh số, chú thích ghi rõ metric và số mẫu; mọi số khớp CSV.
- [ ] **BA4.2. PDF cuối** — mở PR 14:00, merge trước 17:00
  - Xuất `reports/report.pdf`, mở PR; Anh approve, Thành đọc chéo. Merge trước 17:00 để Anh gắn tag.
  - Giờ công cuối.

## Nhắc

- Không push thẳng `main`, không tự merge; nhánh có mã việc (ví dụ `dl/BA1.1-tabnet`), chỉ stage file của việc đó.
- Tập test chỉ dùng ở BA3.1. Seed cố định; notebook in kèm số trong báo cáo để so khi chạy lại.
- Dùng AI thì thêm một dòng vào `reports/evidence/ai-usage-log.md`.
