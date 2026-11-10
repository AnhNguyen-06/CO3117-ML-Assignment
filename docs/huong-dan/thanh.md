# Hướng dẫn công việc: Thành

Bản đồng bộ 10/11/2026. **Hoàn thành 17/11**, giữ review và minh chứng. Quy tắc ở [QUY-UOC](../QUY-UOC.md), lịch tổng ở [GIAO-VIEC](../GIAO-VIEC.md). Phần lịch sử được giữ đầy đủ phía cuối; checklist bên dưới là phần hiện hành.

## Tiến trình và ánh xạ việc cũ → việc mới

| Việc cũ | Trạng thái có bằng chứng | Liên hệ hiện tại |
|---|---|---|
| TH-3.1, TH-3.2 (cây) | Code đã merge qua PR #1, #4, #11 | Nền cleaning/imputation và mô hình cây |
| TH-3.2 (EDA), TH-3.3, TH-3.4 | PR #6, #12, #13 đã merge; giữ công việc và kết quả EDA/E1b | TH1.3 so thêm F1, không làm lại EDA/E1b từ đầu |
| TH-4.1 | Thu gọn E1a còn ba imputer trên LR | TH1.3 |
| TH-4.2 (RF), TH-4.6 (LR/SVM) | Chuyển E5 sang defaults cuối; bỏ DT/SVC-RBF khỏi phạm vi bắt buộc | TH2.1, RF vẫn tám cấu hình |
| TH-5.1, TH-5.6 | E6 của LR/LinearSVC/RF; bỏ DT/SVC-RBF và E10 | TH3.1 |
| TH-3.7, TH-3.9, TH-5.3, TH-6.4 | Minh chứng/LMS vẫn giữ; ba biên bản cũ có trên nhánh, chờ merge; không suy ra ảnh/email đã đủ | TH1.2, TH1.5, TH3.4 |
| TH-3.8 | Hồ sơ/email chưa có xác nhận đầy đủ trong main; không bỏ mất việc | Xác nhận trong biên bản, Quang Anh gửi theo luồng cũ nếu chưa gửi |
| TH-5.4, TH-6.1, TH-6.3 | Chuyển chốt đóng góp và mục Teamwork theo lịch mới | TH4.1 |
| TH-6.5, TH-6.6 | Kiểm zip và nộp bài vẫn giữ | TH4.3 |

<!-- CURRENT-BEGIN -->
## Việc của Thành: thiếu dữ liệu, ba mô hình truyền thống, minh chứng, nộp bài

Lịch 10/11 – 17/11/2026. Bản gốc: [GIAO-VIEC.md](../GIAO-VIEC.md); quy tắc: [QUY-UOC.md](../QUY-UOC.md). Có chỗ khác nhau thì theo hai file đó.

### Tóm tắt

- **File sở hữu:** `eda.py`, `cleaning.py`, `missing.py`, `models_linear.py`, `models_tree.py`; trong `configs/kick.yaml` là `grid.E1a` và `models.*`; thư mục `reports/evidence/`.
- **Thí nghiệm:** E1a (điền thiếu), E5 (LR, LinearSVC, RF), E6 của ba mô hình đó.
- **Báo cáo:** mục 2 (EDA), 4.1 (E1a, E1b), 4.4 (E5), 8 (Teamwork).
- **Việc khác:** biên bản họp, báo cáo tiến độ, theo dõi LMS, nộp bài.
- **PR của bạn do Bảo duyệt. Bạn duyệt PR của Anh** (trong ngày).

### Mốc và họp

| Mốc | Hạn | Phần của bạn |
|---|---|---|
| M1a: chốt preprocessing | T5 12/11, họp 21:00 | E1a đã merge; duyệt PR `defaults` của Anh trước T6 13/11, 10:00 |
| M1b: xong CV mô hình | T7 14/11, 23:59 | E5 ba mô hình đã merge, chạy trên `defaults` cuối |
| M2: kết quả test, nháp báo cáo | T2 16/11, họp 21:00 | E6 ba mô hình; nháp 2, 4.1, 4.4 |
| M3: hoàn tất bài | T3 17/11, 21:00 | mục 8; kiểm zip; nộp nếu nơi nộp đã mở |

Họp: T3 10/11 21:00 (khởi động), T5 12/11 21:00 (M1a), T2 16/11 21:00 (M2, chốt % đóng góp). Bạn ghi biên bản theo `reports/evidence/meetings/_template.md`, lưu trong 24 giờ.

### Checklist

Hạn của việc có PR là hạn **mở PR**.

#### M1a (T3 10/11 – T5 12/11)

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

#### M1b (T6 13/11 – T7 14/11)

- [ ] **TH2.1. E5 cho ba mô hình** — mở PR T7 14/11, 18:00
  - Chỉ chạy **sau khi PR `defaults` đã merge**: `git pull` trước.
  - Chạy `E5-random_forest` (8) trước vì chậm nhất, rồi `E5-logreg` (8), `E5-linear_svm` (6).
  - Đầu ra: `E5-logreg.csv`, `E5-linear_svm.csv`, `E5-random_forest.csv`; hình F1-macro theo `C` cho LR và SVM, theo cấu hình cho RF.
  - Xong khi: 22 dòng trên `defaults` cuối; ghi cấu hình thắng; Bảo approve.
  - RF giữ đúng 8 cấu hình, E5 tổng 22 cấu hình/110 lượt fit. Không tự bỏ trục `min_samples_leaf`. Chậm thì báo nhóm điều phối thời gian/máy chạy trong hạn 17/11; đổi phạm vi cần quyết định nhóm mới.
- [ ] **TH2.2. Nháp mục 2 và 4.1** trong lúc E5 chạy — hạn T7 14/11
  - Mục 2 dùng các `eda_*.csv`, hình và `eda_findings_decisions.md` đã có.
  - Mỗi đợt có bảng hoặc hình mean ± std và 3–5 câu.

#### M2 (CN 15/11 – T2 16/11)

- [ ] **TH3.1. E6 cho LR, SVM, RF** — mở PR CN 15/11, 18:00
  - Dùng đoạn code ở mục 7 của [GIAO-VIEC.md](../GIAO-VIEC.md) (chỉ xét dòng E5 chạy trên `defaults` cuối).
  - Mỗi mô hình đánh giá test **đúng một lần**.
  - Đầu ra: `reports/results/E6/<mô hình>.csv`, `reports/results/preds/<mô hình>.csv` (3 cặp file).
- [ ] **TH3.2. Hình diễn giải** — hạn T2 16/11
  - `reports/figures/E6_rf_importance.png` (độ quan trọng đặc trưng RF), `E6_logreg_coef.png` (hệ số LR lớn nhất theo trị tuyệt đối).
- [ ] **TH3.3. Nháp mục 4.4** (E5, có bảng cấu hình thắng); tổng hợp giờ công tuần vào `reports/evidence/hours/thanh.csv` — hạn T2 16/11
- [ ] **TH3.4. Biên bản họp 16/11** (kết quả E6, ý cho mục 7, % đóng góp); nộp báo cáo tiến độ nếu lịch LMS rơi vào tuần này — hạn T3 17/11

#### M3 (T3 17/11)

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

### Nhắc

- Không push thẳng `main`, không tự merge; nhánh có mã việc (ví dụ `exp/TH1.3-e1a`), chỉ stage file của việc đó.
- Không chạy E5 trên `defaults` v0. Nếu M1a trễ thì E5 trễ theo.
- Tập test chỉ dùng ở TH3.1.
- Dùng AI thì thêm một dòng vào `reports/evidence/ai-usage-log.md`.
<!-- CURRENT-END -->

## Lịch sử phân công trước giảm tải - giữ nguyên nội dung

> Nguồn: `b6f1b250c1cf8b0ba45627b81723ad25d2478798`. Phần dưới là tư liệu lịch sử, **không áp dụng lịch/phạm vi cũ** cho công việc hiện tại. Giữ nguyên checkbox và nội dung nguồn; chỉ lùi cấp tiêu đề để trình bày. Trạng thái mới được ghi ở phía trên, không sửa ngược lịch sử.

<!-- HISTORY-BEGIN -->
### Hướng dẫn công việc: Thành

Bạn lo phần dữ liệu từ lúc tải về tới lúc sạch: EDA, làm sạch, xử lý thiếu dữ liệu, cùng các mô hình cây. Từ 06/11 bạn nhận thêm các mô hình tuyến tính Tuấn Anh để lại (Logistic Regression, LinearSVC, SVC kernel RBF) và mục 9 của báo cáo. Bạn vẫn giữ nhịp cả nhóm: họp, biên bản, minh chứng, bảng đóng góp và nộp bài. Lịch, luật ranh giới tuần, mốc, họp, quy trình, giao diện module và quy trình E6 chung nằm ở [README hướng dẫn](README.md).

| | |
|---|---|
| Công đoạn | EDA, làm sạch, thiếu dữ liệu: E1a, E1b |
| Mô hình | Decision Tree, Random Forest; nhận thêm Logistic Regression, LinearSVC, SVC kernel RBF (`logreg`, `linear_svm`, `svc_rbf`) |
| Vai xuyên suốt | quản lý nhóm và minh chứng: lịch họp, agenda, biên bản (kèm tin nhắn việc đầu tuần), liên lạc thầy (bạn soạn, Quang Anh gửi tiếp trong luồng email cũ), bảng đóng góp, nộp bài; soát số liệu cùng Quang Anh ở W6 |
| File | `modules/eda.py`, `cleaning.py`, `missing.py`, `models_tree.py`, `models_linear.py` (nhận từ Tuấn Anh, đã có trên `main`), `tests/test_cleaning.py`, `tests/test_eda.py`, `reports/evidence/` |
| Mục báo cáo | 2 (phần cây, LR, SVM), 3, 5.1, 6 (phần cây, LR, SVM), 9, 10 |
| Review chéo | Bảo duyệt PR của bạn; bạn duyệt PR của Quang Anh, kể cả PR đụng notebook |
| Tiêu chí chấm gánh chính | hoàn thành pipeline (40%: EDA, tiền xử lý, LR, SVM, cây), làm việc nhóm (5%), bảng phân công trong báo cáo (20%) |
| Giờ công còn lại ước tính | khoảng 38 giờ từ 06/11, cộng họp |

Mã việc `TH-<tuần>.<số>` dùng trong tin nhắn việc đầu tuần, tên nhánh và mô tả PR, ví dụ nhánh `model/TH-4.6-e5-linear`.

`models_linear.py` đã có trên `main` từ PR #7 và đã chạy trong E0 (LR v0 F1-macro 0,655). Bạn không phải viết lại nó: bạn làm chủ để dò siêu tham số (E5), đưa lên test (E6) và viết phần LR, SVM của báo cáo.

#### W3 · T2 02/11 – CN 08/11 · Dựng, cộng việc chia lại

Mốc: M2 · CN 08/11.

- [x] `TH-3.1` Hoàn tất PR #1: giá MMR ≤ 1 thành NaN, test, `random_state` cho `IterativeImputer` (PR #1, #11)
- [ ] `TH-3.2` PR #4 và EDA phần đầu
  - [x] PR #4 (`models_tree.py`) đã merge.
  - [ ] PR #6 đã được PR #12 thay; đóng PR #6 kèm một dòng "thay bằng #12".
- [ ] `TH-3.3` EDA phần còn lại, trên train · PR #12, merge hạn CN 08/11. Bảo duyệt. Kiểm trước khi xin duyệt:
  1. Đủ bảy mục của kế hoạch §6.1: data dictionary, thiếu dữ liệu và giá trá hình, nhãn, cột số (thống kê, histogram theo lớp, độ lệch, ngoại lai IQR, tương quan), cột danh mục (số mức, mức hiếm, tỉ lệ kick theo mức, WheelTypeID ↔ WheelType), dòng trùng và PurchDate, cột ID và cột lộ nhãn.
  2. `disguised_missing` đếm giá ≤ 1, và `kick_rate_by_missing` chạy trên `clean(X)`.
  3. Bảng phát hiện → quyết định (`eda_findings_decisions.md`): mỗi phát hiện dẫn tới một lựa chọn ở kế hoạch §6.2.
  4. Dán vào mô tả PR các ô notebook đã dùng để tạo hình và CSV, để Quang Anh đưa vào notebook nộp.
- [ ] `TH-3.4` E1b · PR #13, merge hạn CN 08/11. PR chỉ có CSV và hình nên Bảo duyệt trong ngày. Kiểm trước: `E1b.csv` có RMSE chia độ lệch chuẩn, ba seed, mean ± std, cho hai tỉ lệ thiếu × bốn imputer; mô tả PR ghi lệnh đã chạy và thời gian của KNN, Iterative.
- [ ] `TH-3.5` Đo trước lưới cây: số đo đã có trong biên bản 01/11 (PR #14); đưa lên lại ở `TH-3.9`.
- [ ] `TH-3.6` Tự học Random Forest: ghi chú đã viết ở PR #14; đưa lên lại ở `TH-3.9`.
- [ ] `TH-3.7` Nhịp nhóm và minh chứng · trong tuần
  1. Xem trang môn trên LMS: hạn nộp BTL chính thức, cách nộp; ghi vào bảng "Hạn nộp" của README hướng dẫn, kèm ngày xem; chưa đăng thì ghi "chưa đăng". Sớm hơn 28/11 thì báo nhóm ngay để cắt việc theo thứ tự ở README hướng dẫn. Kiểm Google Sheet đăng ký nhóm: còn ba tên, chụp màn hình.
  2. Nhận từ Quang Anh PDF các email với thầy (`QA-3.6`), lưu vào thư mục Google Drive chung, không commit (repo sẽ public, email có MSSV).
  3. T7 07/11 gửi agenda: thông qua bản chia lại 06/11; M2 đạt hay chưa; ai nhận repo. CN 08/11 20:00 họp; biên bản ghi Tuấn Anh rút môn, ngày báo, bảng "Ai nhận gì" của README hướng dẫn, và thứ gì chưa vào `main`.
  4. Nhắc cả nhóm ghi giờ công tuần này.
- [ ] `TH-3.8` Soạn email báo thầy nhóm còn ba người · hạn T7 07/11, gửi Quang Anh
  1. Bản nháp tiếng Anh ở kế hoạch Phụ lục A.3; sửa cho đúng lời của nhóm, điền ngày Tuấn Anh rút môn.
  2. Ba câu hỏi: ba số % cộng lại 100% có đúng không; báo cáo ghi phần việc Tuấn Anh đã làm (runner, cấu hình, E0, notebook khung) thế nào; xác nhận bằng văn bản lời cho phép dùng AI viết code mà Tuấn Anh báo lại ngày 18/10.
  3. Thầy trả lời thì chép nguyên văn vào kế hoạch §2 và sửa `TH-6.1`, mục 11 của báo cáo cho khớp.
- [ ] `TH-3.9` Đưa biên bản lên lại · hạn CN 08/11. PR #14 đã đóng mà không merge, nên `main` chưa có biên bản nào.
  1. Mở PR mới `docs/TH-3.9-bien-ban` gồm ba biên bản 21/10, 25/10, 01/11, ghi chú Random Forest, giờ công của bạn; không đụng `modules/`.
  2. Biên bản 08/11 thêm trong 24 giờ sau họp, cùng PR hoặc PR sau.

#### W4 · T2 09/11 – CN 15/11 · Chạy trên CV, cấu hình nền v0

Mốc: M3 · CN 15/11. Tuần này bạn dùng runner, `defaults` v0 và mọi mô hình có trên `main` từ CN 08/11.

- [ ] `TH-4.1` E1a: xử lý chỗ thiếu thật kiểu nào tốt · hạn T6 13/11
  1. `grid.E1a`, mỗi cấu hình đổi đúng một khoá so với `defaults` v0: cột danh mục thiếu ∈ {constant_missing, most_frequent, bỏ cột thiếu trên 90% (`drop_sparse`)}; giá trá hình ∈ {đổi về NaN, giữ nguyên}; cờ thiếu ∈ {không, có}; tất cả × {logreg, random_forest}. Thêm một cấu hình Random Forest tự xử lý NaN: `numeric_imputer: none` và encoder `ordinal_nan`.
  2. Thêm bốn cấu hình imputer cột số (mean, median, KNN, Iterative) × LR: bước "F1-macro của pipeline với từng imputer" của E1b.
  3. Hình ablation có thanh sai số; nhận xét riêng về cờ thiếu và về imputer danh mục, nhất là ở WheelType: thử ngày 31/10 trên Decision Tree mặc định, `constant_missing` cho ROC-AUC 0,62, `most_frequent` chỉ 0,55, vì xe thiếu WheelType có 70% kick trên train.
  4. 3–5 câu vào bản nháp. Đối chiếu slide 65–68 của `Decision_Tree.pdf`: từ scikit-learn 1.4, Random Forest nhận NaN trực tiếp (kế hoạch §6.2).
  5. Mang lựa chọn thắng tới họp CN 15/11 (`QA-4.8`).
- [ ] `TH-4.2` E5 cho cây, trên `defaults` v0 · hạn T7 14/11
  1. Decision Tree: `max_depth`, `min_samples_leaf`. Random Forest: `n_estimators` [300], `max_depth` ∈ {None, 10, 20}, `min_samples_leaf` ∈ {1, 5}, thêm `class_weight` ∈ {None, balanced}.
  2. Biên bản 01/11 đã quyết chạy 5 fold đầy đủ; nếu lưới quá giờ thì dò bằng 3 fold và ghi vào `notes`. Ghi `E5-decision_tree.csv`, `E5-random_forest.csv`.
  3. Độ quan trọng đặc trưng của cây và validation curve theo `max_depth` → hình.
- [ ] `TH-4.3` Vẽ lại hình EDA bằng `plotting.py` (đã có trên `main`) · hạn CN 15/11
- [ ] `TH-4.4` Nháp mục 3 và 5.1 · hạn CN 15/11: gạch đầu dòng và số (data dictionary, thiếu dữ liệu và giá trá hình, bảng phát hiện → quyết định; E1a, E1b).
- [ ] `TH-4.5` Họp M3 (CN 15/11): agenda có mục "chốt `defaults` cuối"; trình bày công đoạn của bạn khoảng 10 phút; biên bản ghi M3 đạt hay chưa.
- [ ] `TH-4.6` E5 cho LR và SVM, trên `defaults` v0 (trước là `TA-4.3`) · hạn T7 14/11
  1. Khối `models.logreg`, `models.linear_svm`, `models.svc_rbf` trong `kick.yaml` là của bạn. LR `C` ∈ {0.01, 0.1, 1, 10}, `class_weight` ∈ {None, balanced}; LinearSVC `C` ∈ {0.1, 1, 10}, thêm `class_weight`; SVC kernel RBF dò `C` và `gamma` trên mẫu con có phân tầng, không quá 20 000 dòng (runner từ chối nhiều hơn; `"max_rows"` trong `MODELS`).
  2. `run_batch("E5-logreg", …)`, tương tự cho hai SVM; ghi `E5-logreg.csv`, `E5-linear_svm.csv`, `E5-svc_rbf.csv`. Validation curve theo `C` → hình.
  3. LR và LinearSVC chạy nhanh (E0 cho thời gian một lần fit); SVC-RBF chậm nhất, chạy trước, trên Colab, để còn giờ nếu phải giảm mẫu con. Nếu cả nhóm trễ, SVC-RBF là việc thứ hai trong thứ tự cắt.
- [ ] `TH-4.7` Tự học LR và SVM · hạn CN 15/11: `Lectures/C3-LogisticRegression.pdf` (2026); `Lectures/SVM.pdf` (2026) và `2016-SVM.pdf` tr. 5–13, 29–38; Müller *Linear Models* (PDF 59–81) và *Support Vector Machines* (106–118); Murphy §17.3 (615–626) nếu cần.

#### W5 · T2 16/11 – CN 22/11 · Lên tập test, đóng băng code

Mốc: M4 · CN 22/11. Tuần này bạn dùng `defaults` cuối, `final_eval` (Quang Anh) và `decision.py` (Bảo), đều đã có trên `main` từ ranh giới trước.

- [ ] `TH-5.1` E6 cho `decision_tree`, `random_forest` theo quy trình E6 chung · hạn T6 20/11: năm bước, cộng permutation importance của Random Forest trên tập test.
- [ ] `TH-5.6` E6 cho `logreg`, `linear_svm`, `svc_rbf` theo quy trình E6 chung (trước là `TA-5.1`) · hạn T6 20/11
  1. Năm bước: E5final, ngưỡng E10 (`decision_function` cho hai SVM, ngưỡng mặc định là 0), `final_eval` đúng một lần trên test, hình riêng (hệ số LR lớn nhất theo trị tuyệt đối), 3–5 câu.
  2. SVC kernel RBF fit trên mẫu con có phân tầng như lúc dò, ghi rõ trong `notes`.
- [ ] `TH-5.2` Viết mục 2 (phần cây, LR, SVM: nguyên lý, dẫn deck của môn, xếp loại sinh/phân biệt, tham số/phi tham số), 3 (Dataset and EDA), 5.1 (thiếu dữ liệu: E1a, E1b) và 6 (phần cây, LR, SVM) · hạn CN 22/11, gửi Bảo ghép
- [ ] `TH-5.3` Nơi nộp bài · hạn T6 20/11: thầy đã chia sẻ thư mục Google Drive để nộp chưa (đề §8)? Chưa thì soạn email hỏi, nhờ Quang Anh gửi trong luồng email cũ.
- [ ] `TH-5.4` Đề xuất bảng đóng góp · họp CN 22/11
  1. Trước họp: gom nhật ký giờ công của ba người, số commit và PR theo người, biên bản; đề xuất ba số % cộng lại 100% (kế hoạch Phụ lục C), theo câu trả lời của thầy ở `TH-3.8`.
  2. Nếu có số lệch khỏi chia đều, soạn ngay tối 22/11 câu hỏi cho thầy về cách quy đổi (kế hoạch §2.4, câu 15), nhờ Quang Anh gửi.
- [ ] `TH-5.5` Nhịp nhóm: biên bản CN 22/11 ghi M4 đạt hay chưa.

#### W6 · T2 23/11 – CN 29/11 · Tổng hợp, chốt báo cáo, chạy thử cuối, đóng gói, nộp

Mốc: v0.9 · T2 23/11; M5 · T4 25/11; M6 · T6 27/11; nộp T7 28/11.

- [ ] `TH-6.8` Viết mục 9 (trước là `TA-6.2`; điều rút ra xuyên các công đoạn, giới hạn, mối đe doạ tính hợp lệ) · hạn T3 24/11, 18:00, gửi Bảo. Dùng `E6_final.csv` có trên `main` từ 18:00 T2. Mục 9 nói rõ ba điều:
  1. Lần chạy thử ngày 25/09 dùng một cách tách test khác (seed 42), chỉ để kiểm tính khả thi, và không lựa chọn nào dựa trên nó.
  2. E5 dò trên `defaults` v0 rồi kiểm lại ba cấu hình đầu trên `defaults` cuối.
  3. SVC-RBF và k-NN chạy trên mẫu con hoặc 3 fold, nên số của chúng kém chắc hơn.
- [ ] `TH-6.1` Viết mục 10 (Teamwork: bảng phân công ba người, tóm tắt biên bản, link minh chứng; cột % để trống; ghi việc Tuấn Anh rút môn và phần việc đã làm theo đúng câu trả lời của thầy ở `TH-3.8`) · hạn T3 24/11, 18:00, gửi Bảo
- [ ] `TH-6.2` Review chéo phần báo cáo Bảo giao · T4 25/11 – T5 26/11
- [ ] `TH-6.3` Chốt bảng đóng góp · T4 25/11, sau buổi học: cả nhóm thống nhất ba số %, ghi vào biên bản; tối đó điền cột % vào mục 10 và báo Bảo.
- [ ] `TH-6.9` Soát số liệu cùng Quang Anh (trước là phần soát số của `TA-6.4`) · T5 26/11 – T6 27/11
  1. Từ output của Run all lần một (`QA-6.7`), so từng số trên test in ra với số trong báo cáo và `E6_final.csv`; chú thích hình ghi rõ số mẫu và metric.
  2. Soạn đoạn tóm tắt kết quả cho README bản cuối (`QA-6.9`), lấy từ `E6_final.csv`.
- [ ] `TH-6.4` Chốt minh chứng · hạn T6 27/11: `reports/evidence/` đủ biên bản mọi buổi họp, link ảnh hoặc video, nhật ký giờ công, nhật ký AI.
- [ ] `TH-6.5` Nhận zip từ Quang Anh tối T6 27/11 và kiểm lại: giải nén được, đủ bốn thư mục, `report.pdf` mở được, báo cáo có bảng đóng góp.
- [ ] `TH-6.6` Nộp · T7 28/11: tải zip lên thư mục Drive của thầy; chụp màn hình xác nhận, gửi nhóm, lưu làm minh chứng.
- [ ] `TH-6.7` CN 29/11 – T2 30/11: trực sự cố; nộp lại nếu Quang Anh phải gắn `v1.1`.

#### Checklist 10 điểm của bạn

- [ ] 40% · EDA có đủ năm thứ đề kể (descriptive statistics, visualization, missing value detection, outlier detection, distribution analysis), gói trong bảy mục của kế hoạch §6.1.
- [ ] 40% · Dữ liệu thiếu được điền thật và so nhiều cách; cột danh mục được mã hoá (cùng Quang Anh). Đó là hai ràng buộc dataset của đề §4.1.
- [ ] 40% · LR, SVM, Random Forest đều chạy và được so với nhau.
- [ ] 25% · E1a, E1b có CSV, hình có thanh sai số, có giải thích vì sao; bảng phát hiện → quyết định; E5 của năm mô hình có validation curve.
- [ ] 20% · Mục 2, 3, 5.1, 6 đúng hạn CN 22/11; mục 9, 10 đúng hạn T3 24/11; bảng phân công và ba số % cộng lại 100%.
- [ ] 5% · Biên bản mọi buổi họp, ảnh hoặc video, lịch sử PR có review.
- [ ] Nộp đúng hạn, đúng chỗ, có ảnh xác nhận.

#### Lỗi hay gặp

- EDA có nhãn chạy trên cả tập test, kể cả chỉ để "xem qua": đó là rò rỉ.
- Điền thiếu trước khi chia dữ liệu, hoặc ngoài Pipeline: imputer học luôn thống kê của phần validation.
- Coi giá MMR bằng 0 hay bằng 1 là một mức giá thật.
- Để `handle_unknown` mặc định ở `OrdinalEncoder`: fold gặp mức lạ là lỗi.
- Tính AUC của LinearSVC từ nhãn 0/1 thay vì từ `decision_function`; chọn ngưỡng 0,5 cho SVM, trong khi ngưỡng mặc định của nó là 0.
- Chạy SVC kernel RBF trên toàn bộ 58 000 dòng: mất hàng giờ.
- Để dồn biên bản tới cuối kỳ mới viết: mất chi tiết, và mất giá trị minh chứng.
<!-- HISTORY-END -->
