# Hướng dẫn công việc: Bảo

Bản đồng bộ 10/11/2026. **Hoàn thành 17/11**, giữ review và minh chứng. Quy tắc ở [QUY-UOC](../QUY-UOC.md), lịch tổng ở [GIAO-VIEC](../GIAO-VIEC.md). Phần lịch sử được giữ đầy đủ phía cuối; checklist bên dưới là phần hiện hành.

## Tiến trình và ánh xạ việc cũ → việc mới

| Việc cũ | Trạng thái có bằng chứng | Liên hệ hiện tại |
|---|---|---|
| BA-3.2 | PR #10/#15 đã đóng, chưa merge; không coi là đã hoàn tất code vào main | BA1.1 dùng PR #17 hoặc PR thay thế |
| BA-3.3, BA-3.4, BA-4.2 | Code và bảy lượt E7 đã có trên nhánh bàn giao; chưa tự tick hoàn tất trên main | BA1.1, BA2.1 |
| BA-3.6 | Khung báo cáo cần link/quyền truy cập để xác nhận | BA1.3 |
| BA-4.6, BA-4.7 | E3/E4 tiếp tục trên nền v0, giữ mô hình và số cấu hình đã chốt | BA1.2 |
| BA-4.8, BA-5.7 | feature_io/lưu ma trận truyền thống chuyển cho Quang Anh | AN2.1, AN3.3; Bảo vẫn giữ biểu diễn TabNet |
| BA-3.5, BA-4.1, BA-5.1, BA-5.4, BA-6.1 | Decision/E10/MLP không còn bắt buộc; giữ code/kết quả trên nhánh cũ | Không phải làm tiếp để tick lịch cũ |
| BA-5.2, BA-5.3 | TabNet test và biểu diễn học được vẫn giữ | BA3.1, BA3.2 |
| BA-6.3, BA-6.4 | Ghép/xuất báo cáo theo hạn 17/11 | BA4.1, BA4.2 |
| Các mục review, tự học, hồ sơ chưa đủ minh chứng | Giữ nội dung nguồn, xác nhận thực tế, không tự tick | Review vẫn theo vòng ba người |

<!-- CURRENT-BEGIN -->
## Việc của Bảo: pipeline deep learning, co giãn và PCA, báo cáo

Lịch 10/11 – 17/11/2026. Bản gốc: [GIAO-VIEC.md](../GIAO-VIEC.md); quy tắc: [QUY-UOC.md](../QUY-UOC.md). Có chỗ khác nhau thì theo hai file đó.

### Tóm tắt

- **File sở hữu:** `scaling_reduction.py`, `tabnet_data.py`, `tabnet_pipeline.py`, `tabnet_experiments.py`; trong `configs/kick.yaml` là `grid.E3`, `E4`, `tabnet`; khung và bản PDF của báo cáo.
- **Thí nghiệm:** E3 (co giãn), E4 (PCA), E7 (TabNet: validation và test).
- **Báo cáo:** mục 1, 4.3 (E3, E4), 6 (TabNet), 9 (AI usage), References; dựng khung, ghép, xuất PDF.
- **Việc khác:** biểu diễn TabNet `.npy`.
- **PR của bạn do Anh duyệt. Bạn duyệt PR của Thành** (trong ngày), kể cả PR `giam-tai`.

### Mốc và họp

| Mốc | Hạn | Phần của bạn |
|---|---|---|
| M1a: chốt preprocessing | T5 12/11, họp 21:00 | E3, E4 đã merge; PR TabNet đã mở; khung báo cáo |
| M1b: xong CV mô hình | T7 14/11, 23:59 | TabNet trên `main` với cấu hình cuối; nháp 1, 4.3 |
| M2: kết quả test, nháp báo cáo | T2 16/11, họp 21:00 | TabNet trên test, `.npy`, nháp 6 |
| M3: hoàn tất bài | T3 17/11, 21:00 | ghép báo cáo, `report.pdf` merge trước 17:00 |

Họp: T3 10/11 21:00 (khởi động), T5 12/11 21:00 (M1a, mang lựa chọn thắng của E3, E4), T2 16/11 21:00 (M2, chốt % đóng góp).

### Checklist

Hạn của việc có PR là hạn **mở PR**.

#### M1a (T3 10/11 – T5 12/11)

- [ ] **BA1.1. Đưa TabNet lên `main` qua PR riêng** — mở PR T4 11/11
  - Cập nhật PR #17 hoặc mở PR mới. Từ nhánh `bao` chỉ lấy file TabNet:
    ```bash
    git checkout origin/bao -- modules/tabnet_data.py modules/tabnet_pipeline.py modules/tabnet_experiments.py reports/results/E7.csv
    ```
  - **Không** mang `cleaning.py`, `missing.py` (bản trên `main` mới hơn), `decision.py`, `models_mlp.py`, `mlp.csv`. Các phần này để nguyên trên nhánh cũ.
  - Xong khi: Anh approve; `pytest -q` đạt; import được trong notebook.
- [ ] **BA1.2. E3 và E4** — mở PR T5 12/11, 12:00
  - E3: none, standard, MinMax [0, 1], MinMax [−1, 1] × LR, LinearSVC (8). Hoà thì giữ standard.
  - E4: PCA trên khối cột số: không, 90%, 95% × LR, LinearSVC, RF (9). So cùng lúc F1-macro CV, số chiều giữ lại và thời gian fit. Nếu gần ngang điểm (trong một fold std), giải thích lựa chọn đơn giản hơn dựa trên số bước, số chiều và chi phí; không mặc định bật PCA chỉ vì mức giảm nằm trong một std.
  - Đầu ra: `E3.csv`, `E4.csv`, hình, bảng số thành phần PCA giữ lại ở 90% và 95%; 3–5 câu mỗi đợt.
  - Xong khi: 17 dòng; Anh approve.
- [ ] **BA1.3. Khung báo cáo** (Google Docs hoặc Overleaf) — hạn T4 11/11
  - Theo khung 9 mục ở mục 6 của [GIAO-VIEC.md](../GIAO-VIEC.md); dưới mỗi mục ghi tên người viết; cả ba mở và sửa được; gửi link nhóm.
- [ ] **BA1.4. Duyệt PR của Thành** (`giam-tai`, E1a, sau đó E5, E6) — trong ngày
  - Đọc diff, kiểm cấu hình, nguồn số, không xoá dòng cũ.

#### M1b (T6 13/11 – T7 14/11)

- [ ] **BA2.1. Cấu hình TabNet cuối** — mở PR T6 13/11
  - Chọn từ 7 lần chạy trong `E7.csv` theo AUC và F1-macro trên **validation** (không nhìn test); ghi vào khối `tabnet`.
  - Vẽ đường loss train và AUC validation theo epoch → `reports/figures/E7_curves.png`.
  - Ghi rõ: E7 chỉ có một lần validation, không có fold std (số 0 trong CSV không có nghĩa là ổn định).
- [ ] **BA2.2. Nháp mục 1 và 4.3** (E3, E4) — hạn T7 14/11
  - Mỗi đợt có bảng hoặc hình mean ± std và 3–5 câu.

#### M2 (CN 15/11 – T2 16/11)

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

#### M3 (T3 17/11)

- [ ] **BA4.1. Ghép báo cáo** — xong 12:00
  - Nhận mục 8 từ Thành lúc 10:00. Viết mục 9 (AI usage, lấy từ `ai-usage-log.md`) và References.
  - Trang đầu có link GitHub và Colab; hình và bảng đánh số, chú thích ghi rõ metric và số mẫu; mọi số khớp CSV.
- [ ] **BA4.2. PDF cuối** — mở PR 14:00, merge trước 17:00
  - Xuất `reports/report.pdf`, mở PR; Anh approve, Thành đọc chéo. Merge trước 17:00 để Anh gắn tag.
  - Giờ công cuối.

### Nhắc

- Không push thẳng `main`, không tự merge; nhánh có mã việc (ví dụ `dl/BA1.1-tabnet`), chỉ stage file của việc đó.
- Tập test chỉ dùng ở BA3.1. Seed cố định; notebook in kèm số trong báo cáo để so khi chạy lại.
- Dùng AI thì thêm một dòng vào `reports/evidence/ai-usage-log.md`.
<!-- CURRENT-END -->

## Lịch sử phân công trước giảm tải - giữ nguyên nội dung

> Nguồn: `b6f1b250c1cf8b0ba45627b81723ad25d2478798`. Phần dưới là tư liệu lịch sử, **không áp dụng lịch/phạm vi cũ** cho công việc hiện tại. Giữ nguyên checkbox và nội dung nguồn; chỉ lùi cấp tiêu đề để trình bày. Trạng thái mới được ghi ở phía trên, không sửa ngược lịch sử.

<!-- HISTORY-BEGIN -->
### Hướng dẫn công việc: Bảo

Bạn làm phần điểm cộng deep learning: pipeline TabNet (E7). Thầy đã nhận TabNet (kế hoạch §2.2, câu 14) sau khi bác MLP, vì thầy xếp MLP vào pipeline truyền thống (câu 13). Ngoài E7, bạn làm MLP trong pipeline truyền thống, công cụ chọn ngưỡng quyết định (E10) mà cả nhóm dùng, và giữ báo cáo: khung, ghép nội dung, thống nhất hình bảng, xuất PDF. Từ 06/11 bạn nhận thêm phần co giãn và PCA Tuấn Anh để lại (E3, E4, mục 5.3), cùng `feature_io.py` và việc lưu mọi file đặc trưng nộp kèm. Lịch, luật ranh giới tuần, mốc, họp, quy trình, giao diện module và quy trình E6 chung nằm ở [README hướng dẫn](README.md).

| | |
|---|---|
| Công đoạn | pipeline deep learning TabNet (E7), ngưỡng quyết định (E10: `decision.py` và hình tổng hợp); nhận thêm co giãn (E3), PCA (E4), lưu file đặc trưng |
| Mô hình | MLP (`MLPClassifier`, thuộc pipeline truyền thống), TabNet |
| Vai xuyên suốt | trưởng báo cáo: khung, ghép nội dung, thống nhất hình bảng, tài liệu tham khảo, mục khai báo AI, xuất PDF |
| File | `modules/models_mlp.py`, `tabnet_pipeline.py`, `decision.py`, `scaling_reduction.py` (nhận từ Tuấn Anh, đã có trên `main`), `feature_io.py`, `tests/test_decision.py`, `tests/test_feature_io.py`, `reports/report.pdf` |
| Mục báo cáo | trang đầu, 1, 2 (phần MLP, TabNet), 5.3, 6 (phần MLP), 7 (phần E10), 8, 11, References, Appendix |
| Review chéo | bạn duyệt PR của Thành; Quang Anh duyệt PR của bạn |
| Tiêu chí chấm gánh chính | pipeline deep learning (+5%), chất lượng báo cáo (20%), đủ sản phẩm (10%: file đặc trưng) |
| Giờ công còn lại ước tính | khoảng 41 giờ từ 06/11, cộng họp |

Ba điều giữ suốt E7 (kế hoạch §3.3):

- E7 là một **pipeline** riêng theo các bước deep learning của đề §2: tiền xử lý tối thiểu → TabNet tự học biểu diễn (mỗi cột danh mục một embedding, mặt nạ chú ý chọn cột) → huấn luyện end-to-end bằng gradient descent → đánh giá bằng đúng metric và tập test của pipeline truyền thống. Không one-hot, không PCA, không đặc trưng E8.
- TabNet thua cũng là một kết quả hợp lệ. Đề cộng điểm khi pipeline deep learning được làm và đem so, không đòi nó thắng.
- Không dò TabNet bằng cách nhìn tập test. Chọn cấu hình trên tập validation cắt từ train.

Mã việc `BA-<tuần>.<số>` dùng trong tin nhắn việc đầu tuần, tên nhánh và mô tả PR, ví dụ nhánh `dl/BA-3.3-tabnet`.

`clean` đã có trên `main` (PR #1, #11), nên E7 không cần bản chép trên nhánh `bao` nữa. `scaling_reduction.py` cũng đã có trên `main` từ PR #7; E3, E4 không cần viết module mới, chỉ cần lưới trong `kick.yaml` và lệnh chạy qua runner.

#### W3 · T2 02/11 – CN 08/11 · Dựng, cộng việc chia lại

Mốc: M2 · CN 08/11. `models_mlp.py`, `decision.py` và link khung báo cáo phải có trước họp CN 08/11, vì hai người kia dùng chúng từ W4.

- [ ] `BA-3.1` Duyệt PR của Thành trong 48 giờ: #12 (EDA) và #13 (E1b, chỉ có CSV và hình nên duyệt trong ngày). Lấy nhánh, chạy `pytest -q`, đối chiếu bảng giao diện và bảy mục EDA ở `TH-3.3`, Approve hoặc Request changes kèm bình luận theo dòng. Lượt review trên GitHub là minh chứng làm việc nhóm.
- [ ] `BA-3.2` Sửa PR #15 cho merge được · mở lại để Quang Anh duyệt muộn nhất T7 07/11
  1. Bỏ `modules/cleaning.py` và `modules/missing.py` khỏi PR: hai file đó đã có trên `main` (PR #11 coi mọi giá MMR ≤ 1 là thiếu); bản trong PR cũ hơn, chọn phía PR khi giải xung đột là mất bản sửa. Cách gọn: `git checkout origin/main -- modules/cleaning.py modules/missing.py` trên nhánh rồi commit.
  2. Đóng PR #10 kèm một dòng "thay bằng #15", vì #15 đã chứa `models_mlp.py`.
  3. `mlp` trong `MODELS` có khoá `"fit_params": get_mlp_fit_params` (hàm `y -> {"model__sample_weight": ...}`). Colab đang có scikit-learn 1.6.1, chưa nhận `sample_weight` ở `MLPClassifier.fit`; hàm phải trả `{}` và in cảnh báo khi bản cài thấp hơn 1.7, thay vì báo lỗi, và báo cáo ghi rõ MLP chạy không cân lớp trên bản đó. Test `test_fit_params_reach_the_model_in_every_fold` của runner chứng minh đường đi.
  4. `tabnet_pipeline.py` dài 223 dòng, quá giới hạn 200: tách phần chuẩn bị dữ liệu (`prepare_tabnet_data`) sang file riêng, ví dụ `tabnet_data.py`.
  5. Điền mô tả PR theo template: mã việc, ngày thử trên Colab, các ô đã kiểm, ô notebook cần thêm.
- [ ] `BA-3.3` `tabnet_pipeline.py` và E7 huấn luyện đầy đủ · hạn CN 08/11
  1. Làm sạch bằng `clean` trên `main`.
  2. Cột số: điền median học trên train, chuẩn hoá, thêm cờ thiếu. TabNet không nhận NaN, nên vẫn phải điền.
  3. Cột danh mục: đổi thành chỉ số nguyên học trên train; thiếu là một mức riêng; mức gặp dưới 10 lần hoặc chưa gặp dùng chung chỉ số 0 (Model còn khoảng 450 mức).
  4. Validation: 10% của phần train, có phân tầng, seed 42. Tập test là file chung `configs/split_kick.json`, chưa mở trước W5.
  5. Trên Colab runtime mới: `pip install pytorch-tabnet==4.1.0`; đo thời gian mỗi epoch.
  6. Cấu hình khởi điểm (kế hoạch §6.5): `n_d = n_a = 16`, `n_steps = 4`, `gamma = 1.5`, `lambda_sparse = 1e-4`; Adam với lr 0,02, `StepLR(step_size=10, gamma=0.9)`; batch 1 024, virtual batch 128; `cat_emb_dim` bằng min(8, ⌈số mức / 2⌉); `TabNetClassifier(cat_idxs=…, cat_dims=…, cat_emb_dim=…, seed=42, device_name="cpu")`.
  7. `fit(…, weights=1)` để lấy mẫu cân bằng hai lớp; theo dõi AUC trên validation; tối đa 60 epoch, dừng khi AUC validation không tăng sau 10 epoch.
  8. `save_model` rồi `load_model`: xác suất trên validation phải trùng. Chạy hai lần cùng seed: xác suất phải trùng.
  9. Ghi mỗi lần chạy vào `reports/results/E7.csv` (metric đo trên validation, cùng tên metric với runner).
- [ ] `BA-3.4` E7 ablation · hạn CN 08/11, trễ thì dời sang W4: 4–6 lần chạy, mỗi lần đổi một khoá so với cấu hình khởi điểm: `n_d = n_a` ∈ {8, 32}; `n_steps` ∈ {3, 5}; embedding 1 chiều cho mọi cột; `weights=0` (không cân lớp). Chọn theo AUC và F1-macro trên validation, không nhìn test. Việc này đứng đầu thứ tự cắt.
- [ ] `BA-3.5` `decision.py` · trong PR #15, merge trước họp CN 08/11
  1. `oof_scores(pipe, X, y, cv_cfg, fit_params=None)`: `cross_val_predict` với `method` đúng thang điểm của mô hình (`predict_proba` lấy cột 1, hay `decision_function`); `fit_params` đưa vào qua tham số `params`.
  2. `best_threshold(y, scores)`: ngưỡng tối đa F1-macro trên điểm out-of-fold; trả cả ngưỡng và F1-macro tại đó.
  3. Một hàm ghi `reports/results/E10/<mô hình>.csv` (tên mô hình, thang điểm, ngưỡng, F1-macro out-of-fold, và các điểm out-of-fold kèm nhãn).
  4. `tests/test_decision.py`: trên dữ liệu giả, ngưỡng tìm được cho F1-macro không thấp hơn ngưỡng mặc định; thang `decision_function` cho ngưỡng quanh 0 chứ không quanh 0,5.
- [ ] `BA-3.6` Khung báo cáo · hạn CN 08/11, gửi link trong họp
  1. Ba người viết nháp trên Google Docs; bạn dàn trang bản cuối, bằng LaTeX trên Overleaf (một mình bạn) hoặc xuất PDF thẳng từ Google Docs.
  2. Viết bằng tiếng Anh. Các mục theo kế hoạch §7: trang đầu, 1 Introduction, 2 Background, 3 Dataset and EDA, 4 System design, 5 Preprocessing and features, 6 Models and tuning, 7 Final evaluation, 8 Deep learning comparison, 9 Findings and limitations, 10 Teamwork, 11 AI usage statement, References, Appendix. Dưới mỗi mục ghi tên người viết chính theo bảng ở kế hoạch §7 (bản 06/11) và hạn.
  3. Quy ước hình và bảng: đánh số; chú thích nói hình chứng minh điều gì, trên bao nhiêu mẫu, đo bằng metric nào; số có độ bất định (mean ± std hoặc CI); hình sinh ra từ code trong notebook.
  4. Chia link, quyền sửa cho cả nhóm.
- [ ] `BA-3.7` Đọc · hạn CN 08/11: Arik & Pfister (2021), "TabNet: Attentive Interpretable Tabular Learning", AAAI, arXiv:1908.07442; README của `pytorch-tabnet` (github.com/dreamquark-ai/tabnet); Guo & Berkhahn (2016), "Entity Embeddings of Categorical Variables", arXiv:1604.06737.

#### W4 · T2 09/11 – CN 15/11 · Chạy trên CV, cấu hình nền v0

Mốc: M3 · CN 15/11. Tuần này bạn dùng runner, `defaults` v0 và mọi mô hình có trên `main` từ CN 08/11, cùng code của chính bạn.

- [ ] `BA-4.1` E5 cho MLP, trên `defaults` v0 · hạn T7 14/11: `hidden_layer_sizes` (vd. (64,), (128, 64)), `alpha` ∈ {1e-4, 1e-3, 1e-2}; `sample_weight` cân bằng qua `fit_params` của runner nếu scikit-learn trên Colab từ 1.7; kiểm `sample_weight` thật sự tới được `MLPClassifier.fit`. Ghi `E5-mlp.csv`.
- [ ] `BA-4.2` E7 xong · hạn CN 15/11
  1. Đường loss train và AUC validation theo epoch (`model.history`).
  2. Độ quan trọng đặc trưng toàn cục (`feature_importances_`), để W6 đặt cạnh các cột sống sót ở E9 và permutation importance của E6.
  3. Mặt nạ `explain()` của vài xe kick.
  4. Hình 2-D (PCA) của embedding cột Make.
  5. Ghi cấu hình TabNet cuối vào khối `tabnet` của `configs/kick.yaml`, để Run all đọc lại; merge `tabnet_pipeline.py` bản cuối trước họp CN 15/11.
- [ ] `BA-4.3` Nháp phần kiến trúc của mục 8 · hạn CN 15/11: sơ đồ các bước quyết định; số tham số tự đếm trên mô hình bạn huấn luyện (tổng số phần tử của các tham số trong `model.network`).
- [ ] `BA-4.4` Nháp mục 1 · hạn CN 15/11: bài toán Kick, mục tiêu, cấu trúc báo cáo; phần đóng góp điền sau E6.
- [ ] `BA-4.5` Họp M3 (CN 15/11): trình bày công đoạn của bạn khoảng 10 phút.
- [ ] `BA-4.6` E3: co giãn ảnh hưởng mô hình nào (trước là `TA-4.1`) · hạn T5 12/11
  1. `grid.E3` trong `kick.yaml`: `scaler` ∈ {none, standard, `{minmax: [0, 1]}`, `{minmax: [-1, 1]}`} × `model` ∈ {logreg, linear_svm, knn, random_forest}: 16 cấu hình, chạy bằng `run_batch("E3", …)`.
  2. k-NN dự đoán chậm trên khoảng 58 000 dòng: chạy CV của nó trên mẫu con có phân tầng hoặc 3 fold, ghi rõ vào cột `notes` và vào báo cáo.
  3. Hình ablation có thanh sai số bằng `plot_ablation` → `reports/figures/E3_scaling.png`.
  4. Đối chiếu với giả thuyết về co giãn ở kế hoạch §6.4: mô hình dùng khoảng cách (k-NN) và mô hình tuyến tính có phạt nhạy với thang đo, cây thì không. Lời giải thích trong báo cáo do bạn tự viết, dựa trên số đo. 3–5 câu vào bản nháp.
  - Xong khi: `E3.csv` đủ 16 cấu hình, có hình, có đoạn nháp.
- [ ] `BA-4.7` E4: PCA 90/95/99% đánh đổi gì (trước là `TA-4.2`) · hạn T7 14/11
  1. `grid.E4`: `pca_variance` ∈ {null, 0.90, 0.95, 0.99} × `model` ∈ {logreg, linear_svm, random_forest}. PCA áp lên khối cột số, sau scaler; runner từ chối PCA trên ma trận one-hot thưa.
  2. Bảng số thành phần giữ lại, F1-macro, thời gian fit. Lúc chọn dataset, PCA trên 14 cột số cần 4, 5, 8 thành phần để giữ 90, 95, 99% phương sai (kế hoạch §4.1); số của bạn có thể khác vì đo trên phần train, sau làm sạch.
  3. Scree plot (phương sai giải thích cộng dồn) → `reports/figures/E4_scree.png`; thêm hình ablation.
  4. Đối chiếu với giả thuyết về PCA và Random Forest ở kế hoạch §6.4; tự giải thích bằng số đo. 3–5 câu vào bản nháp.
- [ ] `BA-4.8` `feature_io.py` (trước là `TA-4.4`) · PR muộn nhất T6 13/11, merge trước họp CN 15/11
  1. `save_dense`: `np.save` dạng float32; tên `features/kick__<cấu_hình>__<split>.npy`, nhãn ở `…_y.npy` (kế hoạch §5.5).
  2. `save_csr_h5`: `h5py` ghi bốn mảng `data`, `indices`, `indptr`, `shape` của ma trận CSR vào một file `.h5`. Thầy trả lời đây là cách chuẩn để lưu ma trận thưa (kế hoạch §2.1 câu 7).
  3. Hàm đọc tương ứng; `write_manifest` ghi cấu hình sinh ra file, shape, sha256, ngày tạo.
  4. `tests/test_feature_io.py`: ghi rồi đọc lại khớp; sha256 khớp manifest.
- [ ] `BA-4.9` Tự học co giãn và PCA · hạn CN 15/11: Müller *Preprocessing and Scaling* (PDF 146–153) và *PCA* (154–169); Murphy §20.1 (687–695).
- [ ] `BA-4.10` Nháp mục 5.3 · hạn CN 15/11: gạch đầu dòng và số của E3, E4. Mang lựa chọn thắng của E3, E4 tới họp (`QA-4.8`).

#### W5 · T2 16/11 – CN 22/11 · Lên tập test, đóng băng code

Mốc: M4 · CN 22/11. Tuần này bạn dùng `defaults` cuối, `final_eval` (Quang Anh) và `feature_io.py` của chính bạn, đều đã có trên `main` từ CN 15/11.

- [ ] `BA-5.1` E6 cho `mlp` theo quy trình E6 chung · hạn T4 18/11: năm bước, `sample_weight` cân bằng ở cả E5final, E10 và `final_eval` (nếu bản scikit-learn cho phép).
- [ ] `BA-5.2` TabNet trên test · hạn T6 20/11
  1. Cấu hình cuối huấn luyện lại trên train (validation cắt từ train); ngưỡng chọn trên điểm validation bằng `best_threshold`, ghi `E10/tabnet.csv`.
  2. Đánh giá đúng một lần trên test với cùng bộ metric: ghi `E6/tabnet.csv` và `preds/tabnet.csv` đúng định dạng của `final_eval`, để `aggregate_e6` của Quang Anh gom được và tự chạy McNemar với mô hình truyền thống dẫn đầu.
  3. Đo mức lệch cho phép khi Run all huấn luyện lại (vài lần chạy lại cùng seed), ghi vào `E6/tabnet.csv` để `compare_with_final` dùng.
- [ ] `BA-5.3` Lưu biểu diễn TabNet qua `feature_io.py` · hạn CN 22/11: biểu diễn học được (đầu vào của lớp `final_mapping`, lấy bằng forward hook), ma trận embedding, mặt nạ; `.npy` kèm manifest.
- [ ] `BA-5.7` Lưu file đặc trưng của cấu hình cuối (trước là `TA-5.2`) · hạn CN 22/11
  1. Ma trận sau tiền xử lý ở `defaults` cuối, của train và test: dựng pipeline bằng `build_pipeline` của runner, bỏ bước mô hình, fit trên train, test chỉ `transform`. Thưa thì `.h5` dạng CSR, đặc thì `.npy` float32; nhãn ở `…_y.npy`; `manifest.json` ghi cấu hình, shape, sha256, ngày tạo (kế hoạch §5.5).
  2. File đặc trưng không commit (`.gitignore` đã chặn `.npy`, `.h5` trong `features/`): đưa lên GitHub Release `features-v1` cùng file của `BA-5.3`, ghi link vào README (Quang Anh) và báo cáo. Manifest thì commit.
  3. Dán vào mô tả PR ô notebook gọi `feature_io.py`, để Quang Anh thêm vào mục "Lưu đặc trưng".
- [ ] `BA-5.4` `plot_thresholds()` trong `decision.py` · PR muộn nhất T6 20/11, merge trước họp CN 22/11
  1. Đọc mọi file trong `reports/results/E10/`; vẽ đường precision–recall của từng mô hình, đánh dấu ngưỡng mặc định và ngưỡng đã chọn; bảng ngưỡng.
  2. Thử trên file của chính bạn (`mlp`, `tabnet`); hàm phải chạy đúng với bất kỳ tập mô hình nào có trong thư mục.
- [ ] `BA-5.5` Viết các mục của bạn · hạn CN 22/11
  1. Trang đầu: tên nhóm, ba thành viên, link repo GitHub (tên mới, tài khoản `AnhNguyen-06`) và link notebook Colab (đề §5 đòi link GitHub nằm trong báo cáo).
  2. Mục 1; mục 2 (phần MLP, TabNet); mục 5.3 (co giãn, PCA: E3, E4); mục 6 (phần MLP).
  3. Mục 11, khai báo AI, lấy từ `reports/evidence/ai-usage-log.md`; ghi cả vào References, vì đề cương §5.4 đòi khai "trong phần tài liệu tham khảo hoặc ghi chú".
  4. References; Appendix (bảng cấu hình đầy đủ).
- [ ] `BA-5.6` Họp M4 (CN 22/11): nhận mục 1–6 và 11 của hai người, bắt đầu thống nhất thuật ngữ, ký hiệu, hình, bảng, trích dẫn; trình bày khoảng 10 phút.

#### W6 · T2 23/11 – CN 29/11 · Tổng hợp, chốt báo cáo, chạy thử cuối, đóng gói, nộp

Mốc: v0.9 · T2 23/11; M5 · T4 25/11; M6 · T6 27/11; nộp T7 28/11.

- [ ] `BA-6.1` Hình E10 · T2 23/11, merge trước 18:00: chạy `plot_thresholds()` trên `main`, commit hình và bảng ngưỡng. Quang Anh chờ PR này để gắn tag `v0.9`.
- [ ] `BA-6.2` Viết mục 7 (phần E10) và mục 8 · hạn T3 24/11, dùng `E6_final.csv` có trên `main` từ 18:00 T2
  1. Mục 8: kiến trúc; đường loss; so với pipeline truyền thống tốt nhất và với MLP; mặt nạ chú ý so với E9; chi phí; khi nào đáng dùng.
  2. TabNet thua thì nói thẳng và đối chiếu Shwartz-Ziv & Armon (2022), "Tabular data: Deep learning is not all you need", *Information Fusion*, arXiv:2106.03253. Tự đọc phần thí nghiệm và kết luận của bài trước khi dẫn; đoạn tóm tắt ở kế hoạch §6.5 soạn với Claude, không dùng thay bài gốc.
- [ ] `BA-6.3` Ghép báo cáo · hạn T4 25/11 (M5)
  1. Nhận mục 9 và 10 không có cột % (Thành), phần E6 của mục 7 (Quang Anh) lúc 18:00 T3 24/11.
  2. Phân review chéo, T4 25/11 – T5 26/11: mỗi mục có một người không phải tác giả đọc.
  3. Kiểm quy tắc hình bảng ở `BA-3.6`; mọi số khớp `E6_final.csv` và các CSV khác.
  4. Sau buổi học T4 25/11, cả nhóm chốt % đóng góp; Thành gửi cột % của mục 10 tối đó.
- [ ] `BA-6.4` PDF cuối · hạn T5 26/11, 20:00: xuất `reports/report.pdf`, mở PR để nó nằm trong tag `v1.0`, báo Quang Anh.
- [ ] `BA-6.5` T6 27/11: Run all in ra số khác báo cáo thì sửa báo cáo ngay trong buổi sáng, xuất lại PDF và merge trước khi Quang Anh gắn tag `v1.0`.

#### Checklist 10 điểm của bạn

- [ ] +5% · E7 là pipeline riêng theo các bước deep learning của đề §2, đánh giá trên cùng tập test, cùng metric, có CI và McNemar với pipeline truyền thống tốt nhất.
- [ ] 40% · Scaler cấu hình được feature range của MinMax; PCA 90% và 95% (thêm 99%).
- [ ] 25% · E3, E4 có CSV, hình có thanh sai số, 3–5 câu giải thích; E10 chọn ngưỡng trên điểm out-of-fold, có đường precision–recall cho mọi mô hình.
- [ ] 20% · Báo cáo đủ mục; trang đầu có link GitHub và link Colab; hình có chú thích tự đọc được; có bảng phân công và % đóng góp; khai báo AI ở mục riêng và trong References.
- [ ] 10% · File đặc trưng của cấu hình cuối (`.npy` hoặc `.h5` CSR) và biểu diễn TabNet, kèm manifest, trên Release `features-v1`.
- [ ] Mục 1, 2 (MLP, TabNet), 5.3, 6 (MLP), 11 đúng hạn CN 22/11; mục 7 (E10), 8 đúng hạn T3 24/11; `report.pdf` giao Quang Anh trước 20:00 T5 26/11.

#### Lỗi hay gặp

- Dò E7 bằng cách nhìn tập test tới khi TabNet thắng: rò rỉ.
- Đưa NaN vào TabNet: phải điền trước.
- Học chỉ số danh mục trên toàn bộ dữ liệu thay vì chỉ trên train.
- So điểm validation của TabNet với điểm CV của mô hình khác: phải so trên cùng tập test ở E6.
- Run all huấn luyện lại TabNet, và số có thể lệch nếu Colab đổi phiên bản torch; notebook in kèm số của báo cáo và mức lệch cho phép (kế hoạch §5.2).
- Gọi MLP là pipeline deep learning trong báo cáo, trong khi thầy đã xếp nó vào pipeline truyền thống.
- Đặt scaler sau ColumnTransformer: `MinMaxScaler` từ chối ma trận thưa; runner đã đặt scaler trong nhánh số, đừng dời nó.
- Lưu file đặc trưng bằng pipeline fit trên cả train lẫn test: rò rỉ.
<!-- HISTORY-END -->
